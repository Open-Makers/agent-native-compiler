use agent_native_compiler::aot;
use agent_native_compiler::api::{AgentRequest, AgentResponse, AgentSession, ProjectionTarget};
use agent_native_compiler::arcade::{
    ArcadeState, INPUT_JUMP, INPUT_LEFT, INPUT_RESET, INPUT_RIGHT, arcade_host, arcade_manifest,
};
use agent_native_compiler::ir::{IrFunc, Op, Terminator, Ty};
use agent_native_compiler::jit::CompiledFunc;
use agent_native_compiler::mcp::MAX_MCP_MESSAGE_BYTES;
use agent_native_compiler::projection;
use agent_native_compiler::verify;
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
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

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&root).expect("create CARGO_TARGET_TMPDIR");
        for _ in 0..64 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = root.join(format!("anc-{label}-{}-{seq}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => return Self { path: candidate },
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create test temp dir: {e}"),
            }
        }
        panic!("exhausted attempts to create unique test temp dir");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fnv1a_framebuffer(fb: &[u32]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &px in fb {
        let bytes = [
            (px & 0xff) as u8,
            ((px >> 8) & 0xff) as u8,
            ((px >> 16) & 0xff) as u8,
            0u8,
        ];
        for b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

#[test]
fn test_aot_build_mario_matches_jit_headless() {
    let tmp = TestTempDir::new("mario-aot");
    let out_bin = tmp.path().join("mario_bin");

    let build_out = Command::new(env!("CARGO_BIN_EXE_agent-native-compiler"))
        .arg("--build")
        .arg(mario_ir_path())
        .arg("-o")
        .arg(&out_bin)
        .output()
        .expect("run --build");
    assert!(
        build_out.status.success(),
        "--build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );
    let meta = fs::metadata(&out_bin).expect("compiled binary must exist");
    assert!(meta.len() > 0, "compiled binary must be non-empty");

    let frames: u64 = 180;
    let inputs: Vec<i64> = (0..frames)
        .map(|frame| match frame {
            0..=4 => 0,
            5..=55 => INPUT_RIGHT | INPUT_JUMP,
            56..=62 => INPUT_RIGHT,
            63..=115 => INPUT_RIGHT | INPUT_JUMP,
            116..=125 => INPUT_RIGHT,
            _ => INPUT_RIGHT | INPUT_JUMP,
        })
        .collect();
    let input_csv = inputs
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");

    let run_out = Command::new(&out_bin)
        .env("ANC_HEADLESS_FRAMES", frames.to_string())
        .env("ANC_HEADLESS_INPUT", &input_csv)
        .output()
        .expect("execute AOT mario_bin");
    assert!(
        run_out.status.success(),
        "AOT binary failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let aot_json: Value = serde_json::from_slice(&run_out.stdout).expect("valid headless JSON");

    // Run exact same 180 scripted frames through Cranelift JIT + arcade_host()
    let mut jit = MarioHarness::new();
    let mut last_ret = 0i64;
    let mut last_fuel = 0u64;
    let mut total_fuel = 0u64;
    let mut total_alloc = 0u64;
    let mut total_drop = 0u64;
    for &inp in &inputs {
        let outcome = jit.step(inp);
        last_ret = outcome.return_value;
        last_fuel = outcome.fuel_consumed;
        total_fuel += outcome.fuel_consumed;
        total_alloc += outcome.buffers_allocated;
        total_drop += outcome.buffers_dropped;
    }
    let jit_hash = fnv1a_framebuffer(&jit.state.lock().unwrap().framebuffer);

    assert!(
        last_ret >= 100,
        "scripted Mario run should score at least 100 points, got {last_ret}"
    );
    assert_eq!(aot_json["frames"].as_u64(), Some(frames));
    assert_eq!(aot_json["traps"].as_u64(), Some(0));
    assert_eq!(aot_json["last_return"].as_i64(), Some(last_ret));
    assert_eq!(aot_json["last_fuel_consumed"].as_u64(), Some(last_fuel));
    assert_eq!(aot_json["total_fuel_consumed"].as_u64(), Some(total_fuel));
    assert_eq!(aot_json["buffers_allocated"].as_u64(), Some(total_alloc));
    assert_eq!(aot_json["buffers_dropped"].as_u64(), Some(total_drop));
    assert_eq!(aot_json["live_buffers_remaining"].as_u64(), Some(0));
    assert_eq!(aot_json["fb_fnv1a"].as_str(), Some(jit_hash.as_str()));
}

#[test]
fn test_aot_cli_default_output_and_flag_validation() {
    let bin = env!("CARGO_BIN_EXE_agent-native-compiler");

    // `-o` without `--build` -> exit code 2
    let status = Command::new(bin)
        .args(["-o", "something"])
        .output()
        .expect("run -o without --build")
        .status;
    assert_eq!(status.code(), Some(2));

    // `--build` + `--mcp` -> exit code 2
    let status = Command::new(bin)
        .arg("--build")
        .arg(mario_ir_path())
        .arg("--mcp")
        .output()
        .expect("run --build --mcp")
        .status;
    assert_eq!(status.code(), Some(2));

    // `--build` + `--dot` -> exit code 2
    let status = Command::new(bin)
        .arg("--build")
        .arg(mario_ir_path())
        .arg("--dot")
        .output()
        .expect("run --build --dot")
        .status;
    assert_eq!(status.code(), Some(2));

    // `--build` + `--arcade` -> exit code 2
    let status = Command::new(bin)
        .arg("--build")
        .arg(mario_ir_path())
        .arg("--arcade")
        .output()
        .expect("run --build --arcade")
        .status;
    assert_eq!(status.code(), Some(2));

    // Default output path strips `.ir.json` -> `./mario` (NOT `./mario.ir`)
    let tmp = TestTempDir::new("default-out");
    let build_out = Command::new(bin)
        .current_dir(tmp.path())
        .arg("--build")
        .arg(mario_ir_path())
        .output()
        .expect("run --build with default output");
    assert!(
        build_out.status.success(),
        "default --build failed: stderr={}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let default_exe = tmp.path().join("mario");
    assert!(
        default_exe.is_file(),
        "expected default output binary at {}",
        default_exe.display()
    );
    assert!(
        !tmp.path().join("mario.ir").exists(),
        "default output must strip .ir.json, not just .json"
    );

    // Overwrite protection: exact path, symlink, and case-insensitive alias (if FS is case-insensitive)
    let copied_ir = tmp.path().join("sample.ir.json");
    fs::copy(mario_ir_path(), &copied_ir).expect("copy sample.ir.json");
    let orig_bytes = fs::read(&copied_ir).unwrap();

    let same_status = Command::new(bin)
        .arg("--build")
        .arg(&copied_ir)
        .arg("-o")
        .arg(&copied_ir)
        .output()
        .expect("run --build overwriting exact input")
        .status;
    assert!(!same_status.success());
    assert_eq!(fs::read(&copied_ir).unwrap(), orig_bytes);

    let upper_alias = tmp.path().join("SAMPLE.IR.JSON");
    if upper_alias.exists() {
        let alias_status = Command::new(bin)
            .arg("--build")
            .arg(&copied_ir)
            .arg("-o")
            .arg(&upper_alias)
            .output()
            .expect("run --build overwriting case-insensitive alias")
            .status;
        assert!(
            !alias_status.success(),
            "case-insensitive output alias must be rejected before linking"
        );
        assert_eq!(fs::read(&copied_ir).unwrap(), orig_bytes);
    }

    #[cfg(unix)]
    {
        let link_path = tmp.path().join("sample_link.bin");
        std::os::unix::fs::symlink(&copied_ir, &link_path).expect("create symlink");
        let link_status = Command::new(bin)
            .arg("--build")
            .arg(&copied_ir)
            .arg("-o")
            .arg(&link_path)
            .output()
            .expect("run --build overwriting symlink to input")
            .status;
        assert!(
            !link_status.success(),
            "symlink pointing to input IR must be rejected"
        );
        assert_eq!(fs::read(&copied_ir).unwrap(), orig_bytes);
    }

    // Pixel-write budget trap + true RAM/framebuffer rollback parity under AOT vs JIT
    // (also uses UTF-8 + hex-adjacent name `budget_éa_trap` to exercise C octal string escaping):
    // - When input == 1: ram.store(0, 999), gfx.clear(0x445566) x 17 -> exceeds 16x screen budget and traps!
    // - When input == 0 && tick == 0: ram.store(0, 777), gfx.clear(0x112233), return 777.
    // - When input == 0 && tick > 0: return ram.load(0) (must still be 777 after rollback!).
    let (mut f, entry, params) = IrFunc::new("budget_éa_trap", vec![Ty::I64, Ty::I64], Ty::I64);
    let (b_check_tick, _) = f.add_block(vec![]);
    let (b_init, _) = f.add_block(vec![]);
    let (b_read, _) = f.add_block(vec![]);
    let (b_trap, _) = f.add_block(vec![]);

    let v_zero = f
        .append_inst(entry, Some(Ty::I64), Op::ConstI64(0))
        .unwrap();
    let v_one = f
        .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
        .unwrap();
    let v_want_trap = f
        .append_inst(entry, Some(Ty::Bool), Op::Eq(params[1], v_one))
        .unwrap();
    f.set_terminator(
        entry,
        Terminator::Branch {
            cond: v_want_trap,
            then_target: b_trap,
            then_args: vec![],
            else_target: b_check_tick,
            else_args: vec![],
        },
    );

    let v_is_tick0 = f
        .append_inst(b_check_tick, Some(Ty::Bool), Op::Eq(params[0], v_zero))
        .unwrap();
    f.set_terminator(
        b_check_tick,
        Terminator::Branch {
            cond: v_is_tick0,
            then_target: b_init,
            then_args: vec![],
            else_target: b_read,
            else_args: vec![],
        },
    );

    // b_init: store 777 in RAM[0] and clear screen to 0x112233
    let v_777 = f
        .append_inst(b_init, Some(Ty::I64), Op::ConstI64(777))
        .unwrap();
    let v_c1 = f
        .append_inst(b_init, Some(Ty::I64), Op::ConstI64(0x112233))
        .unwrap();
    let v_stored = f
        .append_inst(
            b_init,
            Some(Ty::I64),
            Op::CallCap {
                cap: "ram.store".to_string(),
                args: vec![v_zero, v_777],
            },
        )
        .unwrap();
    let _ = f.append_inst(
        b_init,
        Some(Ty::I64),
        Op::CallCap {
            cap: "gfx.clear".to_string(),
            args: vec![v_c1],
        },
    );
    f.set_terminator(b_init, Terminator::Return(v_stored));

    // b_read: read RAM[0] without touching framebuffer
    let v_loaded = f
        .append_inst(
            b_read,
            Some(Ty::I64),
            Op::CallCap {
                cap: "ram.load".to_string(),
                args: vec![v_zero],
            },
        )
        .unwrap();
    f.set_terminator(b_read, Terminator::Return(v_loaded));

    // b_trap: mutate RAM[0] to 999 and clear screen 17 times (> 16x screen pixel budget -> trap!)
    let v_999 = f
        .append_inst(b_trap, Some(Ty::I64), Op::ConstI64(999))
        .unwrap();
    let v_c2 = f
        .append_inst(b_trap, Some(Ty::I64), Op::ConstI64(0x445566))
        .unwrap();
    let _ = f.append_inst(
        b_trap,
        Some(Ty::I64),
        Op::CallCap {
            cap: "ram.store".to_string(),
            args: vec![v_zero, v_999],
        },
    );
    let mut last_clear = v_999;
    for _ in 0..17 {
        last_clear = f
            .append_inst(
                b_trap,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "gfx.clear".to_string(),
                    args: vec![v_c2],
                },
            )
            .unwrap();
    }
    f.set_terminator(b_trap, Terminator::Return(last_clear));

    let manifest = arcade_manifest();
    let verified = verify::verify(&f, &manifest).expect("budget_éa_trap must verify");

    // Check JIT behavior + snapshot rollback
    let compiled = CompiledFunc::compile(&verified).expect("JIT compile");
    let state = Arc::new(Mutex::new(ArcadeState::new()));
    let host = arcade_host(Arc::clone(&state));
    let jit_f0 = compiled.call(&[0, 0], &host).expect("frame 0 must succeed");
    assert_eq!(jit_f0.return_value, 777);
    let jit_hash_f0 = fnv1a_framebuffer(&state.lock().unwrap().framebuffer);
    let snap = state.lock().unwrap().clone();

    let jit_f1 = compiled.call(&[1, 1], &host);
    assert!(jit_f1.is_err(), "frame 1 must trap on pixel-write budget");
    *state.lock().unwrap() = snap;
    let jit_f2 = compiled
        .call(&[1, 0], &host)
        .expect("frame 2 after rollback must succeed");
    assert_eq!(jit_f2.return_value, 777);

    // Build AOT binary directly via `aot::build_arcade_executable`
    let trap_bin = tmp.path().join("budget_trap_bin");
    aot::build_arcade_executable(&verified, &trap_bin).expect("AOT build budget_éa_trap");

    // Default headless behavior: trap on frame 1 exits non-zero
    let aot_fail = Command::new(&trap_bin)
        .env("ANC_HEADLESS_FRAMES", "2")
        .env("ANC_HEADLESS_INPUT", "0,1")
        .output()
        .expect("run trap_bin 2 frames strict");
    assert!(
        !aot_fail.status.success(),
        "frame 1 must trap and exit non-zero in strict headless mode"
    );
    let stderr = String::from_utf8_lossy(&aot_fail.stderr);
    assert!(
        stderr.contains("Runtime trap"),
        "expected trap diagnostic on stderr, got: {stderr}"
    );

    // Continue-on-trap mode: frame 0 sets RAM[0]=777 & fb=0x112233, frame 1 writes RAM[0]=999 & fb=0x445566 then traps,
    // frame 2 reads RAM[0] -> proves both RAM[0]==777 and framebuffer==0x112233 were rolled back!
    let aot_recover = Command::new(&trap_bin)
        .env("ANC_HEADLESS_FRAMES", "3")
        .env("ANC_HEADLESS_INPUT", "0,1,0")
        .env("ANC_HEADLESS_CONTINUE_ON_TRAP", "1")
        .output()
        .expect("run trap_bin 3 frames with rollback");
    assert!(
        aot_recover.status.success(),
        "continue-on-trap run failed: stderr={}",
        String::from_utf8_lossy(&aot_recover.stderr)
    );
    let recover_json: Value = serde_json::from_slice(&aot_recover.stdout).unwrap();
    assert_eq!(recover_json["traps"].as_u64(), Some(1));
    assert_eq!(recover_json["last_return"].as_i64(), Some(777));
    assert_eq!(
        recover_json["fb_fnv1a"].as_str(),
        Some(jit_hash_f0.as_str()),
        "AOT framebuffer must roll back to pre-trap state"
    );
}
