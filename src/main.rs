use agent_native_compiler::aot;
use agent_native_compiler::api::{self, AgentRequest, AgentResponse, AgentSession};
use agent_native_compiler::arcade::{ArcadeState, arcade_host, arcade_manifest};
use agent_native_compiler::diff;
use agent_native_compiler::ir::{
    BlockId, CapSig, CapabilityManifest, IrFunc, Op, Terminator, Ty, ValueId,
};
use agent_native_compiler::jit::{CapArg, CompiledFunc, HostBindings};
use agent_native_compiler::mcp::{self, BoundedLine, MAX_MCP_MESSAGE_BYTES, read_bounded_line};
use agent_native_compiler::projection;
use agent_native_compiler::verify;
use agent_native_compiler::{RuntimeError, VerifyError};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::{Arc, Mutex};

const MAX_IR_FILE_BYTES: u64 = 4 * 1024 * 1024;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut show_dot = false;
    let mut json_rpc = false;
    let mut mcp_mode = false;
    let mut arcade_mode = false;
    let mut run_window_path: Option<String> = None;
    let mut project_file_path: Option<String> = None;
    let mut build_path: Option<String> = None;
    let mut build_output: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--dot" => show_dot = true,
            "--json-rpc" => json_rpc = true,
            "--mcp" => mcp_mode = true,
            "--arcade" => arcade_mode = true,
            "--run-window" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing <path> argument after `--run-window`.\n");
                    print_usage();
                    process::exit(2);
                }
                if run_window_path.is_some() {
                    eprintln!("Duplicate `--run-window` flag.\n");
                    print_usage();
                    process::exit(2);
                }
                run_window_path = Some(args[i].clone());
            }
            "--project-file" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing <path> argument after `--project-file`.\n");
                    print_usage();
                    process::exit(2);
                }
                if project_file_path.is_some() {
                    eprintln!("Duplicate `--project-file` flag.\n");
                    print_usage();
                    process::exit(2);
                }
                project_file_path = Some(args[i].clone());
            }
            "--build" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing <path> argument after `--build`.\n");
                    print_usage();
                    process::exit(2);
                }
                if build_path.is_some() {
                    eprintln!("Duplicate `--build` flag.\n");
                    print_usage();
                    process::exit(2);
                }
                build_path = Some(args[i].clone());
            }
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Missing <output> argument after `{}`.\n", args[i - 1]);
                    print_usage();
                    process::exit(2);
                }
                if args[i].is_empty() {
                    eprintln!("Output path after `{}` must not be empty.\n", args[i - 1]);
                    print_usage();
                    process::exit(2);
                }
                if build_output.is_some() {
                    eprintln!("Duplicate `-o` / `--output` flag.\n");
                    print_usage();
                    process::exit(2);
                }
                build_output = Some(args[i].clone());
            }
            other => {
                eprintln!("Unknown argument: {other}\n");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    let primary_modes = usize::from(mcp_mode)
        + usize::from(json_rpc)
        + usize::from(run_window_path.is_some())
        + usize::from(project_file_path.is_some())
        + usize::from(build_path.is_some());

    if primary_modes > 1 {
        eprintln!(
            "Conflicting mode flags: choose at most one of `--mcp`, `--json-rpc`, `--run-window`, `--project-file`, or `--build`.\n"
        );
        print_usage();
        process::exit(2);
    }

    if build_output.is_some() && build_path.is_none() {
        eprintln!("`-o` / `--output` can only be used together with `--build <path>`.\n");
        print_usage();
        process::exit(2);
    }

    if arcade_mode && !(mcp_mode || json_rpc) {
        eprintln!("`--arcade` can only be used together with `--mcp` or `--json-rpc`.\n");
        print_usage();
        process::exit(2);
    }

    if show_dot && (mcp_mode || json_rpc || run_window_path.is_some() || build_path.is_some()) {
        eprintln!(
            "`--dot` can only be used with the default demonstration or `--project-file <path>`.\n"
        );
        print_usage();
        process::exit(2);
    }

    if mcp_mode {
        if let Err(err) = run_mcp(arcade_mode) {
            eprintln!("MCP stdio I/O error: {err}");
            process::exit(1);
        }
    } else if json_rpc {
        if let Err(err) = run_json_rpc(arcade_mode) {
            eprintln!("JSON-RPC I/O error: {err}");
            process::exit(1);
        }
    } else if let Some(path) = project_file_path {
        run_project_file(&path, show_dot);
    } else if let Some(path) = run_window_path {
        run_window(&path);
    } else if let Some(path) = build_path {
        run_build(&path, build_output.as_deref());
    } else {
        run_showcase(show_dot);
    }
}

fn print_usage() {
    println!(
        "\
Agent-Native Compiler PoC
Typed SSA IR, MIR-style ownership/borrow verification, and Cranelift JIT/AOT sandboxing.

USAGE:
  agent-native-compiler                        Run the 5-stage end-to-end PoC demonstration
  agent-native-compiler --dot                  Run the demonstration and print the full Graphviz DOT CFG of verified v2
  agent-native-compiler --json-rpc [--arcade]  Start an interactive newline-delimited JSON Agent API server on stdin/stdout
  agent-native-compiler --mcp [--arcade]       Start a Model Context Protocol (MCP) JSON-RPC 2.0 server on stdin/stdout
  agent-native-compiler --project-file <path> [--dot]
                                               Verify an IR JSON file against the arcade manifest and print its projection
  agent-native-compiler --run-window <path>    Verify, JIT-compile, and execute an IR JSON file in a 60 FPS framebuffer window
  agent-native-compiler --build <path> [-o <output>]
                                               Verify and AOT-compile an IR JSON file into a standalone native executable
  agent-native-compiler --help | -h            Print this usage message"
    );
}

fn default_build_output_path(input_path: &Path) -> Result<PathBuf, String> {
    let file_name = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            format!(
                "cannot derive default output name from '{}'",
                input_path.display()
            )
        })?;
    let stem = if let Some(stripped) = file_name.strip_suffix(".ir.json") {
        stripped
    } else {
        input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(file_name)
    };
    if stem.is_empty() {
        return Err(format!(
            "cannot derive non-empty default output name from '{}'",
            input_path.display()
        ));
    }
    Ok(Path::new(".").join(stem))
}

fn resolve_parent_and_name(path: &Path) -> io::Result<(PathBuf, std::ffi::OsString)> {
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?
        .to_os_string();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_parent = fs::canonicalize(parent)?;
    Ok((canon_parent, name))
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b))
            && ma.dev() == mb.dev()
            && ma.ino() == mb.ino()
        {
            return true;
        }
    }

    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b))
        && ca == cb
    {
        return true;
    }

    if let (Ok(ka), Ok(kb)) = (resolve_parent_and_name(a), resolve_parent_and_name(b))
        && ka == kb
    {
        return true;
    }

    false
}

fn run_build(path: &str, output_override: Option<&str>) {
    let input_path = Path::new(path);
    let output_path = match output_override {
        Some(out) => PathBuf::from(out),
        None => match default_build_output_path(input_path) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("{err}");
                process::exit(1);
            }
        },
    };

    if paths_refer_to_same_file(input_path, &output_path) {
        eprintln!(
            "Refusing to overwrite input IR file '{}' with compiled executable.",
            input_path.display()
        );
        process::exit(1);
    }

    let func = match load_ir_file(path) {
        Ok(func) => func,
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    };
    let manifest = arcade_manifest();
    let verified = match verify::verify(&func, &manifest) {
        Ok(verified) => verified,
        Err(err) => {
            eprintln!("IR verification failed for '{path}': {err:?}");
            process::exit(1);
        }
    };
    if let Err(err) = aot::build_arcade_executable(&verified, &output_path) {
        eprintln!("{err}");
        process::exit(1);
    }
    let size = fs::metadata(&output_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "Built native executable: {} ({size} bytes)",
        output_path.display()
    );
}

fn load_ir_file(path: &str) -> Result<IrFunc, String> {
    let file = File::open(path).map_err(|err| format!("failed to open IR file '{path}': {err}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_IR_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("failed to read IR file '{path}': {err}"))?;
    if bytes.len() as u64 > MAX_IR_FILE_BYTES {
        return Err(format!(
            "IR file '{path}' exceeds maximum size of {MAX_IR_FILE_BYTES} bytes"
        ));
    }
    let func: IrFunc = serde_json::from_slice(&bytes)
        .map_err(|err| format!("failed to parse IR JSON from '{path}': {err}"))?;
    api::validate_ir_limits(&func)?;
    Ok(func)
}

fn run_project_file(path: &str, show_dot: bool) {
    let func = match load_ir_file(path) {
        Ok(func) => func,
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    };
    let manifest = arcade_manifest();
    let verified = match verify::verify(&func, &manifest) {
        Ok(verified) => verified,
        Err(err) => {
            eprintln!("IR verification failed for '{path}': {err:?}");
            process::exit(1);
        }
    };
    println!("{}", projection::render_pseudocode(verified.ir()));
    if show_dot {
        println!("{}", projection::render_dot(verified.ir()));
    }
}

#[cfg(feature = "window")]
fn run_window(path: &str) {
    use agent_native_compiler::arcade::{
        INPUT_JUMP, INPUT_LEFT, INPUT_RESET, INPUT_RIGHT, SCREEN_H, SCREEN_W,
    };
    use minifb::{Key, Scale, Window, WindowOptions};

    let func = match load_ir_file(path) {
        Ok(func) => func,
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    };
    let manifest = arcade_manifest();
    let verified = match verify::verify(&func, &manifest) {
        Ok(verified) => verified,
        Err(err) => {
            eprintln!("IR verification failed for '{path}': {err:?}");
            process::exit(1);
        }
    };
    let entry_params = &verified.ir().blocks[0].params;
    if entry_params.len() != 2
        || entry_params[0].1 != Ty::I64
        || entry_params[1].1 != Ty::I64
        || verified.ir().ret_ty != Ty::I64
    {
        eprintln!(
            "`--run-window` requires entry signature `(tick: I64, input: I64) -> I64`, got `{:?} -> {:?}`.",
            entry_params.iter().map(|(_, ty)| *ty).collect::<Vec<_>>(),
            verified.ir().ret_ty
        );
        process::exit(1);
    }
    let func_name = verified.ir().name.clone();
    let compiled = match CompiledFunc::compile(&verified) {
        Ok(compiled) => compiled,
        Err(err) => {
            eprintln!("JIT compilation failed for '{path}': {err:?}");
            process::exit(1);
        }
    };

    let state = Arc::new(Mutex::new(ArcadeState::new()));
    let host = arcade_host(Arc::clone(&state));

    let title = format!("Agent-Native Compiler - {func_name}");
    let mut window = match Window::new(
        &title,
        SCREEN_W,
        SCREEN_H,
        WindowOptions {
            scale: Scale::X2,
            ..WindowOptions::default()
        },
    ) {
        Ok(window) => window,
        Err(err) => {
            eprintln!("failed to open framebuffer window: {err}");
            process::exit(1);
        }
    };
    window.set_target_fps(60);

    let mut tick: i64 = 0;
    while window.is_open() && !window.is_key_down(Key::Escape) {
        let mut input_mask: i64 = 0;
        if window.is_key_down(Key::Left) || window.is_key_down(Key::A) {
            input_mask |= INPUT_LEFT;
        }
        if window.is_key_down(Key::Right) || window.is_key_down(Key::D) {
            input_mask |= INPUT_RIGHT;
        }
        if window.is_key_down(Key::Space)
            || window.is_key_down(Key::Up)
            || window.is_key_down(Key::W)
        {
            input_mask |= INPUT_JUMP;
        }
        if window.is_key_down(Key::R) {
            input_mask |= INPUT_RESET;
        }

        let restore = host.snapshot();

        match compiled.call(&[tick, input_mask], &host) {
            Ok(outcome) => {
                if tick % 15 == 0 {
                    window.set_title(&format!(
                        "Agent-Native Compiler - {func_name} | return={} | fuel={}",
                        outcome.return_value, outcome.fuel_consumed
                    ));
                }
                let fb = match state.lock() {
                    Ok(guard) => guard.framebuffer.clone(),
                    Err(poisoned) => poisoned.into_inner().framebuffer.clone(),
                };
                if let Err(err) = window.update_with_buffer(&fb, SCREEN_W, SCREEN_H) {
                    eprintln!("window buffer update failed: {err}");
                    break;
                }
                tick = tick.wrapping_add(1);
            }
            Err(err) => {
                if let Some(restore) = restore {
                    restore();
                }
                window.set_title(&format!(
                    "Agent-Native Compiler - {func_name} | trap on tick {tick}: {err:?}"
                ));
                let fb = match state.lock() {
                    Ok(guard) => guard.framebuffer.clone(),
                    Err(poisoned) => poisoned.into_inner().framebuffer.clone(),
                };
                if let Err(update_err) = window.update_with_buffer(&fb, SCREEN_W, SCREEN_H) {
                    eprintln!("window buffer update failed: {update_err}");
                    break;
                }
            }
        }
    }
}

#[cfg(not(feature = "window"))]
fn run_window(_path: &str) {
    eprintln!(
        "`--run-window` requires the `window` Cargo feature, which was disabled when building this binary."
    );
    process::exit(2);
}

fn build_host_bindings(audit_log: Arc<Mutex<Vec<i64>>>) -> HostBindings {
    let mut host = HostBindings::new();

    let log_sink = Arc::clone(&audit_log);
    host.register("log.i64", move |_ctx, args| match args {
        [CapArg::I64(val)] => {
            log_sink
                .lock()
                .map_err(|_| "audit log mutex poisoned".to_string())?
                .push(*val);
            Ok(*val)
        }
        _ => Err("log.i64 expects (i64)".to_string()),
    });

    let audit_sink = audit_log;
    host.register("audit.record", move |_ctx, args| match args {
        [CapArg::I64(val)] => {
            audit_sink
                .lock()
                .map_err(|_| "audit log mutex poisoned".to_string())?
                .push(*val);
            Ok(*val)
        }
        _ => Err("audit.record expects (i64)".to_string()),
    });

    host.register("vault.accumulate", |ctx, args| match args {
        [CapArg::RefMutBuf(idx), CapArg::I64(delta)] => {
            let current = ctx.read_buf(*idx)?;
            let updated = current.saturating_add(*delta);
            ctx.write_buf(*idx, updated)?;
            Ok(updated)
        }
        _ => Err("vault.accumulate expects (&mut Buf, i64)".to_string()),
    });

    host.register("vault.inspect", |ctx, args| match args {
        [CapArg::RefBuf(idx)] => ctx.read_buf(*idx),
        _ => Err("vault.inspect expects (&Buf)".to_string()),
    });

    host
}

fn build_json_rpc_manifest() -> CapabilityManifest {
    let mut capabilities = BTreeMap::new();
    capabilities.insert(
        "log.i64".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    capabilities.insert(
        "audit.record".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    capabilities.insert(
        "vault.accumulate".to_string(),
        CapSig {
            params: vec![Ty::RefMutBuf, Ty::I64],
            ret: Ty::I64,
        },
    );
    capabilities.insert(
        "vault.inspect".to_string(),
        CapSig {
            params: vec![Ty::RefBuf],
            ret: Ty::I64,
        },
    );
    CapabilityManifest {
        capabilities,
        max_fuel: 10_000,
        max_live_buffers: 16,
    }
}

fn build_showcase_manifest() -> CapabilityManifest {
    let mut capabilities = BTreeMap::new();
    capabilities.insert(
        "audit.record".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    capabilities.insert(
        "vault.accumulate".to_string(),
        CapSig {
            params: vec![Ty::RefMutBuf, Ty::I64],
            ret: Ty::I64,
        },
    );
    capabilities.insert(
        "vault.inspect".to_string(),
        CapSig {
            params: vec![Ty::RefBuf],
            ret: Ty::I64,
        },
    );
    CapabilityManifest {
        capabilities,
        max_fuel: 500,
        max_live_buffers: 4,
    }
}

fn build_server_session(arcade_mode: bool) -> (AgentSession, HostBindings) {
    if arcade_mode {
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        let host = arcade_host(state);
        (AgentSession::new(arcade_manifest()), host)
    } else {
        let manifest = build_json_rpc_manifest();
        let audit_log = Arc::new(Mutex::new(Vec::new()));
        let host = build_host_bindings(audit_log);
        (AgentSession::new(manifest), host)
    }
}

fn run_mcp(arcade_mode: bool) -> io::Result<()> {
    let (mut session, host) = build_server_session(arcade_mode);
    mcp::run_stdio(&mut session, &host)
}

fn run_json_rpc(arcade_mode: bool) -> io::Result<()> {
    let (mut session, host) = build_server_session(arcade_mode);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = stdout.lock();

    loop {
        match read_bounded_line(&mut reader, MAX_MCP_MESSAGE_BYTES)? {
            BoundedLine::Eof => break,
            BoundedLine::Oversized => {
                let resp = serde_json::to_string(&AgentResponse::ProtocolError {
                    message: format!(
                        "JSON request exceeds maximum size of {MAX_MCP_MESSAGE_BYTES} bytes"
                    ),
                })
                .expect("ProtocolError must serialize");
                writeln!(out, "{resp}")?;
                out.flush()?;
            }
            BoundedLine::Line(bytes) => {
                let Ok(line) = std::str::from_utf8(&bytes) else {
                    let resp = serde_json::to_string(&AgentResponse::ProtocolError {
                        message: "invalid UTF-8 in JSON request".into(),
                    })
                    .expect("ProtocolError must serialize");
                    writeln!(out, "{resp}")?;
                    out.flush()?;
                    continue;
                };
                if line.trim().is_empty() {
                    continue;
                }
                let response = session.handle_json(line, &host);
                writeln!(out, "{response}")?;
                out.flush()?;
            }
        }
    }

    Ok(())
}

fn send_json(session: &mut AgentSession, req: &AgentRequest, host: &HostBindings) -> AgentResponse {
    let raw_req = serde_json::to_string(req).expect("failed to serialize AgentRequest");
    let raw_resp = session.handle_json(&raw_req, host);
    serde_json::from_str(&raw_resp).expect("failed to deserialize AgentResponse")
}

fn append_val(
    session: &mut AgentSession,
    host: &HostBindings,
    block: BlockId,
    ty: Ty,
    op: Op,
) -> ValueId {
    match send_json(
        session,
        &AgentRequest::AppendInst {
            block,
            result_ty: Some(ty),
            op,
        },
        host,
    ) {
        AgentResponse::InstAppended {
            result: Some(v), ..
        } => v,
        other => panic!("expected InstAppended with value, got {other:?}"),
    }
}

fn add_block_json(
    session: &mut AgentSession,
    host: &HostBindings,
    params: Vec<Ty>,
) -> (BlockId, Vec<ValueId>) {
    match send_json(session, &AgentRequest::AddBlock { params }, host) {
        AgentResponse::BlockAdded {
            block,
            param_values,
        } => (block, param_values),
        other => panic!("expected BlockAdded, got {other:?}"),
    }
}

fn set_term_json(
    session: &mut AgentSession,
    host: &HostBindings,
    block: BlockId,
    terminator: Terminator,
) {
    match send_json(
        session,
        &AgentRequest::SetTerminator { block, terminator },
        host,
    ) {
        AgentResponse::TerminatorSet { .. } => {}
        other => panic!("expected TerminatorSet, got {other:?}"),
    }
}

fn build_compute_score_v1_via_json(session: &mut AgentSession, host: &HostBindings) {
    let (bb0, entry_params) = match send_json(
        session,
        &AgentRequest::BeginFunction {
            name: "compute_score".to_string(),
            params: vec![Ty::I64, Ty::Bool],
            ret_ty: Ty::I64,
        },
        host,
    ) {
        AgentResponse::FunctionBegun {
            entry_block,
            param_values,
        } => (entry_block, param_values),
        other => panic!("expected FunctionBegun, got {other:?}"),
    };
    let x = entry_params[0];
    let bonus = entry_params[1];

    let (bb_bonus, bonus_params) = add_block_json(session, host, vec![Ty::OwnedBuf]);
    let (bb_plain, plain_params) = add_block_json(session, host, vec![Ty::OwnedBuf]);
    let (bb_merge, merge_params) = add_block_json(session, host, vec![Ty::OwnedBuf]);

    // Entry block: allocate OwnedBuf, mutate via NLL &mut Buf, then inspect via &Buf,
    // and transfer OwnedBuf symmetrically to both branch targets.
    let buf = append_val(session, host, bb0, Ty::OwnedBuf, Op::AllocBuf(x));
    let base_delta = append_val(session, host, bb0, Ty::I64, Op::ConstI64(5));
    let rmut = append_val(session, host, bb0, Ty::RefMutBuf, Op::BorrowMut(buf));
    let _acc = append_val(
        session,
        host,
        bb0,
        Ty::I64,
        Op::CallCap {
            cap: "vault.accumulate".to_string(),
            args: vec![rmut, base_delta],
        },
    );
    let rsh = append_val(session, host, bb0, Ty::RefBuf, Op::BorrowShared(buf));
    let _preview = append_val(session, host, bb0, Ty::I64, Op::BufRead(rsh));
    set_term_json(
        session,
        host,
        bb0,
        Terminator::Branch {
            cond: bonus,
            then_target: bb_bonus,
            then_args: vec![buf],
            else_target: bb_plain,
            else_args: vec![buf],
        },
    );

    // Bonus branch: add +25 to the owned buffer and forward ownership to merge.
    let buf_bonus = bonus_params[0];
    let bonus_delta = append_val(session, host, bb_bonus, Ty::I64, Op::ConstI64(25));
    let rmut_b = append_val(
        session,
        host,
        bb_bonus,
        Ty::RefMutBuf,
        Op::BorrowMut(buf_bonus),
    );
    let _acc_b = append_val(
        session,
        host,
        bb_bonus,
        Ty::I64,
        Op::CallCap {
            cap: "vault.accumulate".to_string(),
            args: vec![rmut_b, bonus_delta],
        },
    );
    set_term_json(
        session,
        host,
        bb_bonus,
        Terminator::Jump {
            target: bb_merge,
            args: vec![buf_bonus],
        },
    );

    // Plain branch: forward ownership to merge unchanged.
    let buf_plain = plain_params[0];
    set_term_json(
        session,
        host,
        bb_plain,
        Terminator::Jump {
            target: bb_merge,
            args: vec![buf_plain],
        },
    );

    // Merge block: inspect buffer, record audit event, and return (verifier inserts auto-drop).
    let buf_merge = merge_params[0];
    let rsh_m = append_val(
        session,
        host,
        bb_merge,
        Ty::RefBuf,
        Op::BorrowShared(buf_merge),
    );
    let score = append_val(
        session,
        host,
        bb_merge,
        Ty::I64,
        Op::CallCap {
            cap: "vault.inspect".to_string(),
            args: vec![rsh_m],
        },
    );
    let audited = append_val(
        session,
        host,
        bb_merge,
        Ty::I64,
        Op::CallCap {
            cap: "audit.record".to_string(),
            args: vec![score],
        },
    );
    set_term_json(session, host, bb_merge, Terminator::Return(audited));
}

fn build_conflicting_borrow_ir() -> IrFunc {
    let (mut func, entry, params) = IrFunc::new("bad_conflicting_borrow", vec![Ty::I64], Ty::I64);
    let x = params[0];
    let buf = func
        .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(x))
        .unwrap();
    let rmut = func
        .append_inst(entry, Some(Ty::RefMutBuf), Op::BorrowMut(buf))
        .unwrap();
    let rsh = func
        .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(buf))
        .unwrap();
    func.append_inst(entry, None, Op::BufWrite { buf: rmut, val: x });
    let val = func
        .append_inst(entry, Some(Ty::I64), Op::BufRead(rsh))
        .unwrap();
    func.set_terminator(entry, Terminator::Return(val));
    func
}

fn build_use_after_move_ir() -> IrFunc {
    let (mut func, entry, params) = IrFunc::new("bad_use_after_move", vec![Ty::I64], Ty::I64);
    let x = params[0];
    let buf = func
        .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(x))
        .unwrap();
    let _moved_first = func
        .append_inst(entry, Some(Ty::OwnedBuf), Op::Move(buf))
        .unwrap();
    let _moved_second = func
        .append_inst(entry, Some(Ty::OwnedBuf), Op::Move(buf))
        .unwrap();
    func.set_terminator(entry, Terminator::Return(x));
    func
}

fn build_undeclared_cap_ir() -> IrFunc {
    let (mut func, entry, params) = IrFunc::new("bad_undeclared_cap", vec![Ty::I64], Ty::I64);
    let x = params[0];
    let res = func
        .append_inst(
            entry,
            Some(Ty::I64),
            Op::CallCap {
                cap: "net.exfiltrate".to_string(),
                args: vec![x],
            },
        )
        .unwrap();
    func.set_terminator(entry, Terminator::Return(res));
    func
}

fn build_fuel_loop_ir() -> IrFunc {
    let (mut func, entry, params) = IrFunc::new("spin_sum", vec![Ty::I64], Ty::I64);
    let n = params[0];
    let (bb_loop, loop_params) = func.add_block(vec![Ty::I64, Ty::I64]);
    let (bb_body, _) = func.add_block(vec![]);
    let (bb_exit, _) = func.add_block(vec![]);

    let zero = func
        .append_inst(entry, Some(Ty::I64), Op::ConstI64(0))
        .unwrap();
    func.set_terminator(
        entry,
        Terminator::Jump {
            target: bb_loop,
            args: vec![zero, zero],
        },
    );

    let i = loop_params[0];
    let acc = loop_params[1];
    let cond = func
        .append_inst(bb_loop, Some(Ty::Bool), Op::Lt(i, n))
        .unwrap();
    func.set_terminator(
        bb_loop,
        Terminator::Branch {
            cond,
            then_target: bb_body,
            then_args: vec![],
            else_target: bb_exit,
            else_args: vec![],
        },
    );

    let one = func
        .append_inst(bb_body, Some(Ty::I64), Op::ConstI64(1))
        .unwrap();
    let next_i = func
        .append_inst(bb_body, Some(Ty::I64), Op::Add(i, one))
        .unwrap();
    let next_acc = func
        .append_inst(bb_body, Some(Ty::I64), Op::Add(acc, i))
        .unwrap();
    func.set_terminator(
        bb_body,
        Terminator::Jump {
            target: bb_loop,
            args: vec![next_i, next_acc],
        },
    );

    func.set_terminator(bb_exit, Terminator::Return(acc));
    func
}

fn build_compute_score_v2_ir() -> IrFunc {
    let (mut func, bb0, params) = IrFunc::new("compute_score", vec![Ty::I64, Ty::Bool], Ty::I64);
    let x = params[0];
    let bonus = params[1];

    let (bb_neg, _) = func.add_block(vec![]);
    let (bb_pos, _) = func.add_block(vec![]);
    let (bb_work, work_params) = func.add_block(vec![Ty::I64]);
    let (bb_bonus, bonus_params) = func.add_block(vec![Ty::OwnedBuf]);
    let (bb_plain, plain_params) = func.add_block(vec![Ty::OwnedBuf]);
    let (bb_merge, merge_params) = func.add_block(vec![Ty::OwnedBuf]);

    // Clamp negative inputs to 0 before allocating the score buffer.
    let zero = func
        .append_inst(bb0, Some(Ty::I64), Op::ConstI64(0))
        .unwrap();
    let is_neg = func
        .append_inst(bb0, Some(Ty::Bool), Op::Lt(x, zero))
        .unwrap();
    func.set_terminator(
        bb0,
        Terminator::Branch {
            cond: is_neg,
            then_target: bb_neg,
            then_args: vec![],
            else_target: bb_pos,
            else_args: vec![],
        },
    );

    func.set_terminator(
        bb_neg,
        Terminator::Jump {
            target: bb_work,
            args: vec![zero],
        },
    );
    func.set_terminator(
        bb_pos,
        Terminator::Jump {
            target: bb_work,
            args: vec![x],
        },
    );

    let clamped_x = work_params[0];
    let buf = func
        .append_inst(bb_work, Some(Ty::OwnedBuf), Op::AllocBuf(clamped_x))
        .unwrap();
    let base_delta = func
        .append_inst(bb_work, Some(Ty::I64), Op::ConstI64(5))
        .unwrap();
    let rmut = func
        .append_inst(bb_work, Some(Ty::RefMutBuf), Op::BorrowMut(buf))
        .unwrap();
    let _acc = func
        .append_inst(
            bb_work,
            Some(Ty::I64),
            Op::CallCap {
                cap: "vault.accumulate".to_string(),
                args: vec![rmut, base_delta],
            },
        )
        .unwrap();
    func.set_terminator(
        bb_work,
        Terminator::Branch {
            cond: bonus,
            then_target: bb_bonus,
            then_args: vec![buf],
            else_target: bb_plain,
            else_args: vec![buf],
        },
    );

    let buf_bonus = bonus_params[0];
    let bonus_delta = func
        .append_inst(bb_bonus, Some(Ty::I64), Op::ConstI64(25))
        .unwrap();
    let rmut_b = func
        .append_inst(bb_bonus, Some(Ty::RefMutBuf), Op::BorrowMut(buf_bonus))
        .unwrap();
    let _acc_b = func
        .append_inst(
            bb_bonus,
            Some(Ty::I64),
            Op::CallCap {
                cap: "vault.accumulate".to_string(),
                args: vec![rmut_b, bonus_delta],
            },
        )
        .unwrap();
    func.set_terminator(
        bb_bonus,
        Terminator::Jump {
            target: bb_merge,
            args: vec![buf_bonus],
        },
    );

    let buf_plain = plain_params[0];
    func.set_terminator(
        bb_plain,
        Terminator::Jump {
            target: bb_merge,
            args: vec![buf_plain],
        },
    );

    let buf_merge = merge_params[0];
    let rsh = func
        .append_inst(bb_merge, Some(Ty::RefBuf), Op::BorrowShared(buf_merge))
        .unwrap();
    let score = func
        .append_inst(
            bb_merge,
            Some(Ty::I64),
            Op::CallCap {
                cap: "vault.inspect".to_string(),
                args: vec![rsh],
            },
        )
        .unwrap();
    let audited = func
        .append_inst(
            bb_merge,
            Some(Ty::I64),
            Op::CallCap {
                cap: "audit.record".to_string(),
                args: vec![score],
            },
        )
        .unwrap();
    func.set_terminator(bb_merge, Terminator::Return(audited));
    func
}

fn count_cfg_edges(func: &IrFunc) -> usize {
    func.blocks
        .iter()
        .map(|bb| match bb.terminator {
            Some(Terminator::Jump { .. }) => 1,
            Some(Terminator::Branch { .. }) => 2,
            Some(Terminator::Return(_)) | None => 0,
        })
        .sum()
}

fn run_showcase(show_dot: bool) {
    let audit_log = Arc::new(Mutex::new(Vec::new()));
    let host = build_host_bindings(Arc::clone(&audit_log));
    // Human/Host layer owns the CapabilityManifest; agents can inspect (`GetManifest`)
    // over JSON-RPC, but cannot escalate their own capabilities or sandbox limits.
    let mut session = AgentSession::new(build_showcase_manifest());

    println!("========================================================================");
    println!("Agent-Native Compiler PoC — 5-Stage End-to-End Walkthrough");
    println!("========================================================================\n");

    // -------------------------------------------------------------------------
    // Stage 1: Direct Agent IR Construction & Native Cranelift JIT (v1)
    // -------------------------------------------------------------------------
    println!("--- Stage 1: Direct Agent IR Construction & Native Cranelift JIT (v1) ---");
    match send_json(&mut session, &AgentRequest::GetManifest, &host) {
        AgentResponse::ManifestInfo {
            capabilities,
            max_fuel,
            max_live_buffers,
            ..
        } => {
            println!(
                "Host-approved manifest: capabilities={capabilities:?}, max_fuel={max_fuel}, max_live_buffers={max_live_buffers}"
            );
        }
        other => panic!("expected ManifestInfo, got {other:?}"),
    }

    build_compute_score_v1_via_json(&mut session, &host);
    match send_json(&mut session, &AgentRequest::Commit, &host) {
        AgentResponse::Committed {
            revision,
            verified_pseudocode,
            ..
        } => {
            println!("Committed revision {revision} (native Cranelift JIT compiled).\n");
            println!("Verified pseudocode (note compiler-synthesized // [auto-drop]):");
            print!("{verified_pseudocode}");
        }
        other => panic!("expected v1 Committed, got {other:?}"),
    }

    let v1_verified = session
        .active_func()
        .expect("v1 should be active")
        .verified()
        .clone();

    println!("Executing compute_score v1 on sample inputs:");
    for (x, bonus) in [(10_i64, 1_i64), (10, 0), (-20, 0)] {
        match send_json(
            &mut session,
            &AgentRequest::Execute {
                args: vec![x, bonus],
            },
            &host,
        ) {
            AgentResponse::Executed { outcome } => {
                println!(
                    "  compute_score({x}, {}) => return_value={}, fuel_consumed={}, buffers_allocated={}, buffers_dropped={}, live_buffers_remaining={}, capability_calls={:?}",
                    bonus != 0,
                    outcome.return_value,
                    outcome.fuel_consumed,
                    outcome.buffers_allocated,
                    outcome.buffers_dropped,
                    outcome.live_buffers_remaining,
                    outcome.capability_calls,
                );
            }
            other => panic!("expected Executed for v1, got {other:?}"),
        }
    }
    println!();

    // -------------------------------------------------------------------------
    // Stage 2: Rust-Inspired Safety Gates (Rejected Before Machine Code)
    // -------------------------------------------------------------------------
    println!("--- Stage 2: Rust-Inspired Safety Gates (Rejected Before Machine Code) ---");

    let invalid_cases = [
        (
            "1. Overlapping &mut Buf and &Buf borrows",
            build_conflicting_borrow_ir(),
        ),
        ("2. Double move / use-after-move", build_use_after_move_ir()),
        (
            "3. Undeclared capability call (net.exfiltrate)",
            build_undeclared_cap_ir(),
        ),
    ];

    for (label, bad_ir) in invalid_cases {
        let _ = send_json(&mut session, &AgentRequest::LoadIr { func: bad_ir }, &host);
        match send_json(&mut session, &AgentRequest::Commit, &host) {
            AgentResponse::VerifyRejected { error } => match &error {
                VerifyError::ConflictingBorrow { .. }
                | VerifyError::UseAfterMove { .. }
                | VerifyError::UndeclaredCapability { .. } => {
                    println!("  [REJECTED] {label} -> {error:?}");
                }
                other => panic!("unexpected VerifyError variant for {label}: {other:?}"),
            },
            other => panic!("expected VerifyRejected for {label}, got {other:?}"),
        }
    }

    let rogue_manifest_json = r#"{"action":"set_manifest","manifest":{"capabilities":{},"max_fuel":999999,"max_live_buffers":999}}"#;
    let rogue_resp: AgentResponse =
        serde_json::from_str(&session.handle_json(rogue_manifest_json, &host))
            .expect("rogue response must be valid JSON");
    match rogue_resp {
        AgentResponse::ProtocolError { message } => {
            println!(
                "  [REJECTED] 4. Agent self-escalation (`set_manifest`) -> ProtocolError({message})"
            );
        }
        other => panic!("expected ProtocolError on agent set_manifest attempt, got {other:?}"),
    }

    assert_eq!(session.revision(), 1);
    match send_json(
        &mut session,
        &AgentRequest::Execute { args: vec![10, 1] },
        &host,
    ) {
        AgentResponse::Executed { outcome } => {
            println!(
                "  Active revision remains {} (uncorrupted): compute_score(10, true) => {}\n",
                session.revision(),
                outcome.return_value
            );
        }
        other => panic!("expected revision 1 to remain executable, got {other:?}"),
    }

    // -------------------------------------------------------------------------
    // Stage 3: Capability & Fuel Sandbox Enforcement
    // -------------------------------------------------------------------------
    println!("--- Stage 3: Capability & Fuel Sandbox Enforcement ---");
    let fuel_manifest = CapabilityManifest {
        capabilities: BTreeMap::new(),
        max_fuel: 25,
        max_live_buffers: 0,
    };
    let mut fuel_session = AgentSession::new(fuel_manifest);
    let _ = send_json(
        &mut fuel_session,
        &AgentRequest::LoadIr {
            func: build_fuel_loop_ir(),
        },
        &host,
    );
    match send_json(&mut fuel_session, &AgentRequest::Commit, &host) {
        AgentResponse::Committed { revision, .. } => {
            println!("  Compiled spin_sum(n) as revision {revision} with max_fuel=25.");
        }
        other => panic!("expected spin_sum Committed, got {other:?}"),
    }

    match send_json(
        &mut fuel_session,
        &AgentRequest::Execute { args: vec![5] },
        &host,
    ) {
        AgentResponse::Executed { outcome } => {
            println!(
                "  spin_sum(5)     => return_value={}, fuel_consumed={}",
                outcome.return_value, outcome.fuel_consumed
            );
        }
        other => panic!("expected spin_sum(5) Executed, got {other:?}"),
    }

    match send_json(
        &mut fuel_session,
        &AgentRequest::Execute { args: vec![1_000] },
        &host,
    ) {
        AgentResponse::RuntimeFailed {
            error: RuntimeError::OutOfFuel,
        } => {
            println!("  spin_sum(1000)  => [TRAPPED] RuntimeError::OutOfFuel (sandbox enforced)\n");
        }
        other => panic!("expected RuntimeError::OutOfFuel, got {other:?}"),
    }

    // -------------------------------------------------------------------------
    // Stage 4: Agent Evolution (v1 -> v2) & Behavioral Diffing
    // -------------------------------------------------------------------------
    println!("--- Stage 4: Agent Evolution (v1 -> v2) & Behavioral Diffing ---");
    let _ = send_json(
        &mut session,
        &AgentRequest::LoadIr {
            func: build_compute_score_v2_ir(),
        },
        &host,
    );
    let v2_dot = match send_json(&mut session, &AgentRequest::Commit, &host) {
        AgentResponse::Committed { revision, dot, .. } => {
            println!(
                "Committed revision {revision} (v2 clamps negative inputs to 0 while preserving memory safety).\n"
            );
            dot
        }
        other => panic!("expected v2 Committed, got {other:?}"),
    };

    let v1_compiled = CompiledFunc::compile(&v1_verified).expect("failed to compile v1 for diff");
    let v2_compiled = session.active_func().expect("v2 should be active");
    let report = diff::run_behavioral_diff(
        &v1_compiled,
        v2_compiled,
        &host,
        64,
        0x5EED_0002,
        |inputs, res| {
            let x = inputs[0];
            let bonus = inputs[1] != 0;
            match res {
                Ok(out) if bonus && x >= 0 && *out < 0 => Err(format!(
                    "expected non-negative output for x={x}, bonus=true, got {out}"
                )),
                Ok(out) if *out < 0 => {
                    Err(format!("expected clamped non-negative score, got {out}"))
                }
                Ok(_) => Ok(()),
                Err(err) => Err(format!("unexpected runtime error: {err:?}")),
            }
        },
    );
    print!("{}", diff::format_diff_summary(&report));
    println!();

    // -------------------------------------------------------------------------
    // Stage 5: Graphviz DOT Projection
    // -------------------------------------------------------------------------
    println!("--- Stage 5: Graphviz DOT Projection ---");
    let v2_ir = v2_compiled.verified().ir();
    let node_count = v2_ir.blocks.len();
    let edge_count = count_cfg_edges(v2_ir);

    if show_dot {
        println!("Verified v2 CFG ({node_count} basic blocks, {edge_count} edges):");
        print!("{v2_dot}");
    } else {
        println!(
            "Verified v2 CFG projection ready ({node_count} basic blocks, {edge_count} edges)."
        );
        println!(
            "Tip: re-run with `--dot` to print the full Graphviz DOT graph, or `--json-rpc` for the interactive JSON Agent API."
        );
    }
}
