use agent_native_compiler::api::{AgentRequest, AgentResponse, AgentSession, ProjectionTarget};
use agent_native_compiler::arcade::{
    ArcadeState, INPUT_JUMP, INPUT_LEFT, INPUT_RESET, INPUT_RIGHT, arcade_host, arcade_manifest,
};
use agent_native_compiler::ir::IrFunc;
use agent_native_compiler::jit::CompiledFunc;
use agent_native_compiler::mcp::MAX_MCP_MESSAGE_BYTES;
use agent_native_compiler::projection;
use agent_native_compiler::verify;
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

const RAM_X: usize = 1;
const RAM_Y: usize = 2;
const RAM_VY: usize = 4;
const RAM_ON_GROUND: usize = 5;
const RAM_PREV_INPUT: usize = 7;
const RAM_SCORE: usize = 8;
const RAM_LIVES: usize = 9;
const RAM_COINS: usize = 10;
const RAM_GAME_STATE: usize = 11;
const RAM_INVULN: usize = 12;
const RAM_GOOMBA0_X: usize = 112;
const RAM_GOOMBA0_ALIVE: usize = 116;

fn mario_ir_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("mario.ir.json")
}

fn load_mario_ir() -> (String, IrFunc) {
    let raw = fs::read_to_string(mario_ir_path()).expect("examples/mario.ir.json must exist");
    let func: IrFunc =
        serde_json::from_str(&raw).expect("examples/mario.ir.json must deserialize as IrFunc");
    (raw, func)
}

struct MarioHarness {
    compiled: CompiledFunc,
    state: Arc<Mutex<ArcadeState>>,
    host: agent_native_compiler::jit::HostBindings,
    tick: i64,
}

impl MarioHarness {
    fn new() -> Self {
        let (_, func) = load_mario_ir();
        let manifest = arcade_manifest();
        let verified = verify::verify(&func, &manifest).expect("mario_frame must verify");
        let compiled = CompiledFunc::compile(&verified).expect("mario_frame must JIT-compile");
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        let host = arcade_host(Arc::clone(&state));
        Self {
            compiled,
            state,
            host,
            tick: 0,
        }
    }

    fn step(&mut self, input: i64) -> agent_native_compiler::ExecOutcome {
        let out = self
            .compiled
            .call(&[self.tick, input], &self.host)
            .expect("mario_frame execution must succeed");
        assert_eq!(
            out.live_buffers_remaining, 0,
            "tick {} leaked live buffers",
            self.tick
        );
        assert!(
            out.fuel_consumed < 5_000,
            "tick {} exceeded fuel target: {}",
            self.tick,
            out.fuel_consumed
        );
        self.tick += 1;
        out
    }

    fn ram(&self, slot: usize) -> i64 {
        self.state.lock().unwrap().ram[slot]
    }

    fn px(&self) -> i64 {
        self.ram(RAM_X) / 16
    }

    fn py(&self) -> i64 {
        self.ram(RAM_Y) / 16
    }

    fn prev_jump(&self) -> bool {
        (self.ram(RAM_PREV_INPUT) & INPUT_JUMP) != 0
    }

    fn move_to_x(&mut self, target_x: i64, max_frames: usize) {
        for _ in 0..max_frames {
            let x = self.px();
            if (x - target_x).abs() <= 2 {
                break;
            }
            let input = if x < target_x {
                INPUT_RIGHT
            } else {
                INPUT_LEFT
            };
            self.step(input);
        }
        // Let horizontal velocity settle to 0
        for _ in 0..15 {
            self.step(0);
        }
    }

    fn jump_over_pipe(&mut self, pipe_x: i64) {
        // Walk close to pipe left edge, jump with right held until past pipe
        for _ in 0..200 {
            let x = self.px();
            if x >= pipe_x + 32 && self.ram(RAM_ON_GROUND) == 1 {
                break;
            }
            let need_jump = x + 12 >= pipe_x - 24
                && x < pipe_x + 28
                && self.ram(RAM_ON_GROUND) == 1
                && !self.prev_jump();
            let input = if need_jump || self.ram(RAM_ON_GROUND) == 0 {
                INPUT_RIGHT | INPUT_JUMP
            } else {
                INPUT_RIGHT
            };
            self.step(input);
        }
    }
}

#[test]
fn mario_verify_compile_export_roundtrip_and_render() {
    let (raw, func) = load_mario_ir();
    assert!(
        raw.len() < 700_000,
        "examples/mario.ir.json too large: {} bytes",
        raw.len()
    );
    assert!(func.blocks.len() < 250, "too many blocks");
    assert!(func.values.len() < 6_000, "too many values");
    assert_eq!(func.name, "mario_frame");

    let manifest = arcade_manifest();
    let verified = verify::verify(&func, &manifest).expect("verify failed");
    let pseudo = projection::render_pseudocode(verified.ir());
    assert!(
        pseudo.contains("[auto-drop]"),
        "verified pseudocode must include [auto-drop] ownership elaboration"
    );

    // ExportIr round-trip via AgentSession
    let state = Arc::new(Mutex::new(ArcadeState::new()));
    let host = arcade_host(Arc::clone(&state));
    let mut session = AgentSession::new(manifest);
    assert!(matches!(
        session.handle(AgentRequest::LoadIr { func: func.clone() }, &host),
        AgentResponse::IrLoaded { .. }
    ));
    assert!(matches!(
        session.handle(AgentRequest::Commit, &host),
        AgentResponse::Committed { .. }
    ));
    let exported = match session.handle(
        AgentRequest::ExportIr {
            target: Some(ProjectionTarget::Active),
        },
        &host,
    ) {
        AgentResponse::IrExported { func } => func,
        other => panic!("expected IrExported, got {other:?}"),
    };
    assert_eq!(exported, func, "ExportIr must round-trip cleanly");

    let out = match session.handle(AgentRequest::Execute { args: vec![0, 0] }, &host) {
        AgentResponse::Executed { outcome } => outcome,
        other => panic!("expected Executed, got {other:?}"),
    };
    assert_eq!(out.return_value, 0);
    assert_eq!(out.live_buffers_remaining, 0);
    assert!(out.fuel_consumed < 5_000);

    // Framebuffer contains distinct sky, ground grass, Mario red, and HUD bar colors.
    let fb = &state.lock().unwrap().framebuffer;
    assert!(fb.contains(&0x5C94FC), "missing sky color");
    assert!(fb.contains(&0x38C028), "missing grass color");
    assert!(fb.contains(&0xE4001B), "missing Mario red color");
    assert!(fb.contains(&0x101828), "missing HUD bar color");
}

#[test]
fn mario_idle_and_rising_edge_jump() {
    let mut game = MarioHarness::new();

    // Idle frames keep Mario grounded at (32, 184)
    for _ in 0..10 {
        game.step(0);
        assert_eq!(game.px(), 32);
        assert_eq!(game.py(), 184);
        assert_eq!(game.ram(RAM_ON_GROUND), 1);
    }

    // Hold INPUT_JUMP continuously for 80 frames: must jump once, land, and NOT re-jump!
    let mut min_y = 184;
    let mut landed_after_jump = false;
    for _ in 0..80 {
        game.step(INPUT_JUMP);
        let y = game.py();
        if y < min_y {
            min_y = y;
        }
        if min_y < 140 && y == 184 && game.ram(RAM_ON_GROUND) == 1 {
            landed_after_jump = true;
        } else if landed_after_jump {
            assert_eq!(
                y, 184,
                "Mario must not re-jump while INPUT_JUMP remains continuously held"
            );
            assert_eq!(game.ram(RAM_ON_GROUND), 1);
        }
    }
    assert!(
        min_y < 140,
        "rising-edge jump must launch Mario upward, got min_y={min_y}"
    );
    assert!(landed_after_jump, "Mario must land back on ground");
}

#[test]
fn mario_question_block_bump_awards_once() {
    let mut game = MarioHarness::new();
    // Move under the first ?-block at x=144..160, y=144..160
    game.move_to_x(146, 120);
    assert_eq!(game.ram(RAM_COINS), 0);
    assert_eq!(game.ram(RAM_SCORE), 0);

    // Jump straight up to bump the ?-block
    let mut last_ret = 0;
    for _ in 0..55 {
        last_ret = game.step(INPUT_JUMP).return_value;
    }
    assert_eq!(game.ram(RAM_COINS), 1, "bumping ?-block must award 1 coin");
    assert_eq!(game.ram(RAM_SCORE), 100, "bumping ?-block must award +100");
    assert_eq!(
        last_ret, 100,
        "return value must reflect vault-inspected score"
    );

    // Release jump and settle on ground
    for _ in 0..10 {
        game.step(0);
    }
    assert_eq!(game.ram(RAM_ON_GROUND), 1);

    // Jump again to bump the same ?-block a second time: must NOT double-award!
    for _ in 0..55 {
        game.step(INPUT_JUMP);
    }
    assert_eq!(game.ram(RAM_COINS), 1, "used ?-block must not award again");
    assert_eq!(
        game.ram(RAM_SCORE),
        100,
        "used ?-block must not score again"
    );
}

#[test]
fn mario_stomp_goomba_bounces_and_scores() {
    let mut game = MarioHarness::new();
    // Clear Pipe 0 (x=240..268) to enter Goomba 0's patrol zone [276..412]
    game.jump_over_pipe(240);
    assert_eq!(game.ram(RAM_GOOMBA0_ALIVE), 1);

    let score_before = game.ram(RAM_SCORE);
    let mut stomped = false;
    let mut bounced_vy = 0;

    // Track Goomba 0 and jump onto it from above
    for _ in 0..300 {
        let mx = game.px();
        let gx = game.ram(RAM_GOOMBA0_X) / 16;
        let dx = gx - mx;
        let mut input = if dx > 2 {
            INPUT_RIGHT
        } else if dx < -2 {
            INPUT_LEFT
        } else {
            0
        };
        // Jump when approaching Goomba 0 within ~36px (respecting rising-edge jump)
        if (dx.abs() < 36 && game.ram(RAM_ON_GROUND) == 1 && !game.prev_jump())
            || (game.ram(RAM_ON_GROUND) == 0 && game.ram(RAM_VY) < 0)
        {
            input |= INPUT_JUMP;
        }
        game.step(input);

        if game.ram(RAM_GOOMBA0_ALIVE) == 0 {
            stomped = true;
            bounced_vy = game.ram(RAM_VY);
            break;
        }
    }

    assert!(stomped, "Mario should stomp Goomba 0 from above");
    assert!(
        bounced_vy < 0,
        "stomping Goomba must bounce Mario upward, got vy={bounced_vy}"
    );
    assert_eq!(
        game.ram(RAM_SCORE),
        score_before + 200,
        "stomping Goomba must award +200 score"
    );
}

#[test]
fn mario_pit_fall_game_over_and_reset() {
    let mut game = MarioHarness::new();
    game.step(0);
    assert_eq!(game.ram(RAM_LIVES), 3);
    assert_eq!(game.ram(RAM_GAME_STATE), 0);

    // Lose all 3 lives by walking into the pit at x=560..612
    for expected_lives_after in [2, 1, 0] {
        // Jump over Pipe 0 (x=240) and Pipe 1 (x=430), also hop over Goomba 0 if nearby
        let mut fell = false;
        for _ in 0..500 {
            let x = game.px();
            let gx = game.ram(RAM_GOOMBA0_X) / 16;
            let g_alive = game.ram(RAM_GOOMBA0_ALIVE) == 1;
            let near_pipe0 = (210..268).contains(&x);
            let near_pipe1 = (398..458).contains(&x);
            let near_goomba0 = g_alive && (gx - x).abs() < 28 && x < 420;

            let want_jump = (near_pipe0 || near_pipe1 || near_goomba0)
                && game.ram(RAM_ON_GROUND) == 1
                && !game.prev_jump();
            let input = if want_jump || (game.ram(RAM_ON_GROUND) == 0 && x < 540) {
                INPUT_RIGHT | INPUT_JUMP
            } else if x < 580 {
                INPUT_RIGHT
            } else {
                0
            };
            game.step(input);

            if game.ram(RAM_LIVES) == expected_lives_after {
                fell = true;
                break;
            }
        }
        assert!(
            fell,
            "Mario must lose a life in the pit (expected lives={expected_lives_after}, actual={})",
            game.ram(RAM_LIVES)
        );
        if expected_lives_after > 0 {
            assert_eq!(game.px(), 32, "Mario must respawn at x=32");
            assert_eq!(game.py(), 184, "Mario must respawn at y=184");
            assert!(game.ram(RAM_INVULN) > 0, "respawn must grant invuln_timer");
            assert_eq!(game.ram(RAM_GAME_STATE), 0);
        } else {
            assert_eq!(
                game.ram(RAM_GAME_STATE),
                2,
                "0 lives must enter game_state=2 (Game Over)"
            );
        }
    }

    // Confirm Game Over freezes physics until INPUT_RESET is pressed
    let frozen_x = game.ram(RAM_X);
    for _ in 0..10 {
        game.step(INPUT_RIGHT | INPUT_JUMP);
        assert_eq!(game.ram(RAM_GAME_STATE), 2);
        assert_eq!(game.ram(RAM_X), frozen_x);
    }

    // Press INPUT_RESET (R) -> full reset!
    let out = game.step(INPUT_RESET);
    assert_eq!(out.return_value, 0);
    assert_eq!(game.ram(RAM_LIVES), 3);
    assert_eq!(game.ram(RAM_SCORE), 0);
    assert_eq!(game.ram(RAM_GAME_STATE), 0);
    assert_eq!(game.px(), 32);
    assert_eq!(game.py(), 184);
}

#[test]
fn mario_full_course_flagpole_victory() {
    let mut game = MarioHarness::new();
    let mut won = false;

    for _ in 0..1500 {
        let x = game.px();
        let og = game.ram(RAM_ON_GROUND) == 1;

        // Check obstacles ahead: Pipe 0 (240), Pipe 1 (430), Pit (560..612), Pipe 2 (960), Goombas
        let jump_obstacle = (212..242).contains(&x)
            || (400..432).contains(&x)
            || (540..562).contains(&x)
            || (930..962).contains(&x);

        let mut near_goomba = false;
        for g in 0..3 {
            let base = 112 + g * 5;
            if game.ram(base + 4) == 1 {
                let gx = game.ram(base) / 16;
                if gx >= x && gx - x < 34 {
                    near_goomba = true;
                }
            }
        }

        let input = if ((jump_obstacle || near_goomba) && og && !game.prev_jump()) || !og {
            INPUT_RIGHT | INPUT_JUMP
        } else {
            INPUT_RIGHT
        };

        game.step(input);
        if game.ram(RAM_GAME_STATE) == 1 {
            won = true;
            break;
        }
    }

    assert!(
        won,
        "Mario must reach the flagpole at x=1480 (ended at x={}, lives={}, state={})",
        game.px(),
        game.ram(RAM_LIVES),
        game.ram(RAM_GAME_STATE)
    );
    assert!(
        game.ram(RAM_SCORE) >= 1000,
        "flagpole victory must award +1000 bonus, got score={}",
        game.ram(RAM_SCORE)
    );
}

#[test]
fn mario_mcp_arcade_subprocess_e2e() {
    let (raw_ir, expected_func) = load_mario_ir();
    let ir_val: Value = serde_json::from_str(&raw_ir).expect("valid IR JSON");

    let mut child = Command::new(env!("CARGO_BIN_EXE_agent-native-compiler"))
        .args(["--mcp", "--arcade"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn --mcp --arcade");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    fn rpc(stdin: &mut impl Write, reader: &mut impl BufRead, payload: Value) -> Value {
        let line = serde_json::to_string(&payload).unwrap();
        assert!(
            line.len() < MAX_MCP_MESSAGE_BYTES,
            "MCP request exceeds MAX_MCP_MESSAGE_BYTES ({} >= {})",
            line.len(),
            MAX_MCP_MESSAGE_BYTES
        );
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).unwrap();
        serde_json::from_str(&resp_line).expect("valid JSON-RPC response")
    }

    // 1. Initialize
    let init = rpc(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "mario-e2e", "version": "1.0" }
            }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");

    // 2. Notification (no response)
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    stdin.flush().unwrap();

    // 3. load_ir with the ENTIRE examples/mario.ir.json
    let load_resp = rpc(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "load_ir",
                "arguments": { "func": ir_val }
            }
        }),
    );
    assert_ne!(load_resp["result"]["isError"], true);
    let load_body: Value =
        serde_json::from_str(load_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(load_body["status"], "ir_loaded");
    assert_eq!(load_body["name"], "mario_frame");

    // 4. commit
    let commit_resp = rpc(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "commit",
                "arguments": {}
            }
        }),
    );
    assert_ne!(commit_resp["result"]["isError"], true);
    let commit_body: Value = serde_json::from_str(
        commit_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(commit_body["status"], "committed");
    assert!(
        commit_body["verified_pseudocode"]
            .as_str()
            .unwrap()
            .contains("[auto-drop]")
    );

    // 5. execute several ticks
    for (idx, args) in [[0, 0], [1, INPUT_RIGHT], [2, INPUT_RIGHT | INPUT_JUMP]]
        .iter()
        .enumerate()
    {
        let exec_resp = rpc(
            &mut stdin,
            &mut reader,
            json!({
                "jsonrpc": "2.0",
                "id": 10 + idx,
                "method": "tools/call",
                "params": {
                    "name": "execute",
                    "arguments": { "args": args }
                }
            }),
        );
        assert_ne!(exec_resp["result"]["isError"], true);
        let exec_body: Value =
            serde_json::from_str(exec_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(exec_body["status"], "executed");
        assert_eq!(exec_body["outcome"]["live_buffers_remaining"], 0);
        assert!(exec_body["outcome"]["fuel_consumed"].as_u64().unwrap() < 5_000);
    }

    // 6. export_ir
    let export_resp = rpc(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "export_ir",
                "arguments": { "target": "active" }
            }
        }),
    );
    assert_ne!(export_resp["result"]["isError"], true);
    let export_body: Value = serde_json::from_str(
        export_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(export_body["status"], "ir_exported");
    let exported_func: IrFunc = serde_json::from_value(export_body["func"].clone()).unwrap();
    assert_eq!(exported_func, expected_func);

    drop(stdin);
    let status = child.wait().expect("wait for mcp subprocess");
    assert!(status.success(), "mcp subprocess exited with {status}");
}
