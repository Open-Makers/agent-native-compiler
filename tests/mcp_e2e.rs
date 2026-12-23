use agent_native_compiler::api::AgentSession;
use agent_native_compiler::ir::{CapSig, CapabilityManifest, IrFunc, Op, Terminator, Ty};
use agent_native_compiler::jit::{CapArg, HostBindings};
use agent_native_compiler::mcp::{
    LATEST_PROTOCOL_VERSION, MAX_MCP_MESSAGE_BYTES, SUPPORTED_PROTOCOL_VERSIONS, handle_mcp_line,
    run_stdio_with_io,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Write};
use std::process::{Command, Stdio};

fn vault_manifest() -> CapabilityManifest {
    let mut capabilities = BTreeMap::new();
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
        max_live_buffers: 64,
    }
}

fn vault_host() -> HostBindings {
    let mut host = HostBindings::new();
    host.register("vault.accumulate", |ctx, args| match args {
        [CapArg::RefMutBuf(idx), CapArg::I64(delta)] => {
            let current = ctx.read_buf(*idx)?;
            let updated = current.wrapping_add(*delta);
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

fn send_raw(session: &mut AgentSession, host: &HostBindings, raw: &[u8]) -> Option<Value> {
    handle_mcp_line(raw, session, host)
        .map(|line| serde_json::from_str(&line).expect("MCP response must be valid JSON"))
}

fn send_json(session: &mut AgentSession, host: &HostBindings, payload: &Value) -> Value {
    let bytes = serde_json::to_vec(payload).expect("request JSON must serialize");
    send_raw(session, host, &bytes).expect("expected a JSON-RPC response")
}

fn call_tool(
    session: &mut AgentSession,
    host: &HostBindings,
    id: Value,
    name: &str,
    arguments: Option<Value>,
) -> Value {
    let mut params = serde_json::Map::new();
    params.insert("name".to_string(), Value::String(name.to_string()));
    if let Some(args) = arguments {
        params.insert("arguments".to_string(), args);
    }
    send_json(
        session,
        host,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": Value::Object(params),
        }),
    )
}

fn parse_tool_text(resp: &Value) -> Value {
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("tool response must contain text content");
    serde_json::from_str(text).expect("tool text content must be valid JSON")
}

// ============================================================================
// 1. Initialize, Protocol Version Negotiation, Notifications, and Ping
// ============================================================================

#[test]
fn mcp_initialize_version_negotiation_and_notifications() {
    let mut session = AgentSession::new(CapabilityManifest::default());
    let host = HostBindings::new();

    assert_eq!(LATEST_PROTOCOL_VERSION, "2025-06-18");
    assert!(SUPPORTED_PROTOCOL_VERSIONS.contains(&"2025-06-18"));
    assert!(SUPPORTED_PROTOCOL_VERSIONS.contains(&"2025-03-26"));
    assert!(SUPPORTED_PROTOCOL_VERSIONS.contains(&"2024-11-05"));

    // Latest protocol version with clientInfo and _meta metadata.
    let init_latest = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0.0" },
                "_meta": { "progressToken": "init-tok" }
            }
        }),
    );
    assert_eq!(init_latest["jsonrpc"], "2.0");
    assert_eq!(init_latest["id"], 1);
    assert!(init_latest.get("error").is_none());
    assert_eq!(init_latest["result"]["protocolVersion"], "2025-06-18");
    assert!(init_latest["result"]["capabilities"]["tools"].is_object());
    assert_eq!(
        init_latest["result"]["serverInfo"]["name"],
        "agent-native-compiler"
    );
    let instructions = init_latest["result"]["instructions"]
        .as_str()
        .expect("initialize result must include instructions");
    assert!(!instructions.trim().is_empty());

    // Earlier supported protocol versions echo back verbatim.
    let init_2025_03 = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": "init-2025-03",
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {}
            }
        }),
    );
    assert_eq!(init_2025_03["id"], "init-2025-03");
    assert_eq!(init_2025_03["result"]["protocolVersion"], "2025-03-26");

    let init_prev = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": "init-2024",
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {}
            }
        }),
    );
    assert_eq!(init_prev["id"], "init-2024");
    assert_eq!(init_prev["result"]["protocolVersion"], "2024-11-05");

    // Unknown future protocol version falls back to latest supported version.
    let init_unknown = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "initialize",
            "params": {
                "protocolVersion": "2099-01-01",
                "capabilities": {}
            }
        }),
    );
    assert_eq!(init_unknown["id"], 3);
    assert_eq!(
        init_unknown["result"]["protocolVersion"],
        LATEST_PROTOCOL_VERSION
    );

    // Missing protocolVersion returns JSON-RPC invalid params (-32602).
    let init_missing = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "initialize",
            "params": {
                "capabilities": {}
            }
        }),
    );
    assert_eq!(init_missing["id"], 4);
    assert_eq!(init_missing["error"]["code"], -32602);

    // Notifications, blank/whitespace lines, and client responses produce zero stdout frames.
    assert!(
        send_raw(
            &mut session,
            &host,
            br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
        )
        .is_none()
    );
    assert!(
        send_raw(
            &mut session,
            &host,
            br#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1,"reason":"user"}}"#
        )
        .is_none()
    );
    assert!(
        send_raw(
            &mut session,
            &host,
            br#"{"jsonrpc":"2.0","method":"notifications/unknown_custom","params":{"k":1}}"#
        )
        .is_none()
    );
    assert!(send_raw(&mut session, &host, b"").is_none());
    assert!(send_raw(&mut session, &host, b"   \t\r\n").is_none());
    assert!(
        send_raw(
            &mut session,
            &host,
            br#"{"jsonrpc":"2.0","id":99,"result":{}}"#
        )
        .is_none()
    );

    // Ping returns an empty JSON object.
    let ping = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "ping"
        }),
    );
    assert_eq!(ping["jsonrpc"], "2.0");
    assert_eq!(ping["id"], 5);
    assert_eq!(ping["result"], json!({}));
}

// ============================================================================
// 2. tools/list, Schema Invariants, Privilege Boundary, and Smuggling Defense
// ============================================================================

#[test]
fn mcp_tools_list_schemas_and_privilege_boundary() {
    let mut session = AgentSession::new(vault_manifest());
    let host = vault_host();

    let list_resp = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/list"
        }),
    );
    assert_eq!(list_resp["id"], 10);
    assert!(list_resp.get("error").is_none());

    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools/list must return a tools array");
    let expected_names: BTreeSet<&str> = [
        "get_manifest",
        "begin_function",
        "add_block",
        "append_inst",
        "set_terminator",
        "load_ir",
        "commit",
        "execute",
        "project",
        "export_ir",
        "behavioral_diff",
    ]
    .into_iter()
    .collect();

    let actual_names: BTreeSet<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().expect("tool must have a string name"))
        .collect();
    assert_eq!(tools.len(), 11);
    assert_eq!(actual_names, expected_names);
    assert!(!actual_names.contains("set_manifest"));

    // Verify every tool schema satisfies strict cross-client object schema invariants.
    for tool in tools {
        let name = tool["name"].as_str().unwrap_or("<unknown>");
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["type"], "object",
            "tool `{name}` inputSchema must have type=object"
        );
        assert!(
            schema["properties"].is_object(),
            "tool `{name}` inputSchema must have a properties object"
        );
        assert_eq!(
            schema["additionalProperties"], false,
            "tool `{name}` inputSchema must set additionalProperties=false"
        );
        assert!(
            schema.get("oneOf").is_none(),
            "tool `{name}` inputSchema must not have top-level oneOf"
        );
        assert!(
            schema.get("anyOf").is_none(),
            "tool `{name}` inputSchema must not have top-level anyOf"
        );
        for (prop_name, prop_schema) in schema["properties"].as_object().unwrap() {
            assert!(
                prop_schema["type"].is_string(),
                "tool `{name}` property `{prop_name}` must use a single string type (no type arrays)"
            );
            if prop_schema["type"] == "object" {
                let nested_props = prop_schema["properties"]
                    .as_object()
                    .expect("nested object schema must declare properties");
                assert!(
                    !nested_props.is_empty(),
                    "tool `{name}` property `{prop_name}` must have non-empty properties"
                );
            }
        }
        if name == "behavioral_diff" {
            assert_eq!(
                tool["annotations"]["readOnlyHint"], false,
                "behavioral_diff executes host capabilities and must not claim readOnlyHint=true"
            );
        }
    }

    // Privilege boundary: set_manifest is never exposed as a callable MCP tool.
    let set_manifest_resp = call_tool(
        &mut session,
        &host,
        json!(11),
        "set_manifest",
        Some(json!({})),
    );
    assert_eq!(set_manifest_resp["id"], 11);
    assert_eq!(set_manifest_resp["error"]["code"], -32602);

    // Action-smuggling and unknown-field rejection on get_manifest.
    let smuggle_resp = call_tool(
        &mut session,
        &host,
        json!(12),
        "get_manifest",
        Some(json!({ "action": "commit" })),
    );
    assert!(smuggle_resp.get("error").is_none());
    assert_eq!(smuggle_resp["result"]["isError"], true);

    let unknown_field_resp = call_tool(
        &mut session,
        &host,
        json!(13),
        "get_manifest",
        Some(json!({ "foo": 1 })),
    );
    assert!(unknown_field_resp.get("error").is_none());
    assert_eq!(unknown_field_resp["result"]["isError"], true);

    // Empty-argument tools accept omitted arguments, null arguments, empty object, and params._meta.
    let gm_omitted = call_tool(&mut session, &host, json!(14), "get_manifest", None);
    assert_eq!(gm_omitted["result"]["isError"], false);

    let gm_null = call_tool(
        &mut session,
        &host,
        json!(15),
        "get_manifest",
        Some(Value::Null),
    );
    assert_eq!(gm_null["result"]["isError"], false);

    let gm_empty = call_tool(
        &mut session,
        &host,
        json!(16),
        "get_manifest",
        Some(json!({})),
    );
    assert_eq!(gm_empty["result"]["isError"], false);

    let gm_with_meta = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {
                "name": "get_manifest",
                "arguments": {},
                "_meta": { "progressToken": "tok-1" }
            }
        }),
    );
    assert_eq!(gm_with_meta["result"]["isError"], false);

    // Prepare a trivial draft so `commit` can also be verified with omitted, null, {}, and _meta.
    let _ = call_tool(
        &mut session,
        &host,
        json!(18),
        "begin_function",
        Some(json!({ "name": "id_fn", "params": ["I64"], "ret_ty": "I64" })),
    );
    let _ = call_tool(
        &mut session,
        &host,
        json!(19),
        "set_terminator",
        Some(json!({ "block": 0, "terminator": { "Return": 0 } })),
    );

    let commit_omitted = call_tool(&mut session, &host, json!(20), "commit", None);
    assert_eq!(commit_omitted["result"]["isError"], false);

    let commit_null = call_tool(&mut session, &host, json!(21), "commit", Some(Value::Null));
    assert_eq!(commit_null["result"]["isError"], false);

    let commit_empty_meta = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "commit",
                "arguments": {},
                "_meta": { "progressToken": "tok-1" }
            }
        }),
    );
    assert_eq!(commit_empty_meta["result"]["isError"], false);
}

// ============================================================================
// 3. Full IR -> Verify -> JIT -> Execute -> Verifier Rejection -> Diff Lifecycle
// ============================================================================

#[test]
fn mcp_full_ir_jit_lifecycle_verifier_feedback_and_diff() {
    let mut session = AgentSession::new(vault_manifest());
    let host = vault_host();

    // 1. Inspect capability manifest and signatures.
    let manifest_resp = call_tool(
        &mut session,
        &host,
        json!(1),
        "get_manifest",
        Some(json!({})),
    );
    assert_eq!(manifest_resp["result"]["isError"], false);
    let acc_sig = &manifest_resp["result"]["structuredContent"]["signatures"]["vault.accumulate"];
    assert_eq!(acc_sig["params"], json!(["RefMutBuf", "I64"]));
    assert_eq!(acc_sig["ret"], json!("I64"));
    let inspect_sig = &manifest_resp["result"]["structuredContent"]["signatures"]["vault.inspect"];
    assert_eq!(inspect_sig["params"], json!(["RefBuf"]));
    assert_eq!(inspect_sig["ret"], json!("I64"));

    // 2. Build v1: allocate buffer with x, accumulate +2 via capability, borrow shared, read, return.
    let begin = call_tool(
        &mut session,
        &host,
        json!(2),
        "begin_function",
        Some(json!({
            "name": "vault_add_two",
            "params": ["I64"],
            "ret_ty": "I64"
        })),
    );
    assert_eq!(begin["result"]["isError"], false);
    let begin_data = parse_tool_text(&begin);
    let entry_block = begin_data["entry_block"].as_u64().expect("entry_block u64");
    let x_val = begin_data["param_values"][0].as_u64().expect("x ValueId");

    let alloc = call_tool(
        &mut session,
        &host,
        json!(3),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "OwnedBuf",
            "op": { "AllocBuf": x_val }
        })),
    );
    assert_eq!(alloc["result"]["isError"], false);
    let buf = parse_tool_text(&alloc)["result"]
        .as_u64()
        .expect("buf ValueId");

    let two_inst = call_tool(
        &mut session,
        &host,
        json!(4),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "I64",
            "op": { "ConstI64": 2 }
        })),
    );
    assert_eq!(two_inst["result"]["isError"], false);
    let two = parse_tool_text(&two_inst)["result"]
        .as_u64()
        .expect("two ValueId");

    let r_mut_inst = call_tool(
        &mut session,
        &host,
        json!(5),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "RefMutBuf",
            "op": { "BorrowMut": buf }
        })),
    );
    assert_eq!(r_mut_inst["result"]["isError"], false);
    let r_mut = parse_tool_text(&r_mut_inst)["result"]
        .as_u64()
        .expect("r_mut ValueId");

    let cap_inst = call_tool(
        &mut session,
        &host,
        json!(6),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "I64",
            "op": {
                "CallCap": {
                    "cap": "vault.accumulate",
                    "args": [r_mut, two]
                }
            }
        })),
    );
    assert_eq!(cap_inst["result"]["isError"], false);

    let r_shared_inst = call_tool(
        &mut session,
        &host,
        json!(7),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "RefBuf",
            "op": { "BorrowShared": buf }
        })),
    );
    assert_eq!(r_shared_inst["result"]["isError"], false);
    let r_shared = parse_tool_text(&r_shared_inst)["result"]
        .as_u64()
        .expect("r_shared ValueId");

    let read_inst = call_tool(
        &mut session,
        &host,
        json!(8),
        "append_inst",
        Some(json!({
            "block": entry_block,
            "result_ty": "I64",
            "op": { "BufRead": r_shared }
        })),
    );
    assert_eq!(read_inst["result"]["isError"], false);
    let read_val = parse_tool_text(&read_inst)["result"]
        .as_u64()
        .expect("read_val ValueId");

    let term = call_tool(
        &mut session,
        &host,
        json!(9),
        "set_terminator",
        Some(json!({
            "block": entry_block,
            "terminator": { "Return": read_val }
        })),
    );
    assert_eq!(term["result"]["isError"], false);

    let commit_v1 = call_tool(&mut session, &host, json!(10), "commit", Some(json!({})));
    assert_eq!(commit_v1["result"]["isError"], false);
    let commit_v1_data = parse_tool_text(&commit_v1);
    assert_eq!(commit_v1_data["status"], "committed");
    assert_eq!(commit_v1_data["revision"], 1);
    assert!(
        commit_v1_data["verified_pseudocode"]
            .as_str()
            .expect("verified_pseudocode string")
            .contains("[auto-drop]")
    );

    // 3. Execute v1 with [40] -> 42 and zero live buffers remaining.
    let exec_v1 = call_tool(
        &mut session,
        &host,
        json!(11),
        "execute",
        Some(json!({ "args": [40] })),
    );
    assert_eq!(exec_v1["result"]["isError"], false);
    let exec_v1_data = parse_tool_text(&exec_v1);
    assert_eq!(exec_v1_data["status"], "executed");
    assert_eq!(exec_v1_data["outcome"]["return_value"], 42);
    assert_eq!(exec_v1_data["outcome"]["live_buffers_remaining"], 0);

    // 4. Attempt invalid draft with overlapping &mut Buf and &Buf -> verify_rejected, v1 stays active.
    let bad_begin = call_tool(
        &mut session,
        &host,
        json!(12),
        "begin_function",
        Some(json!({
            "name": "bad_overlap",
            "params": ["I64"],
            "ret_ty": "I64"
        })),
    );
    let bad_x = parse_tool_text(&bad_begin)["param_values"][0]
        .as_u64()
        .expect("bad_x ValueId");
    let bad_buf = parse_tool_text(&call_tool(
        &mut session,
        &host,
        json!(13),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "OwnedBuf",
            "op": { "AllocBuf": bad_x }
        })),
    ))["result"]
        .as_u64()
        .expect("bad_buf ValueId");
    let bad_rmut = parse_tool_text(&call_tool(
        &mut session,
        &host,
        json!(14),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "RefMutBuf",
            "op": { "BorrowMut": bad_buf }
        })),
    ))["result"]
        .as_u64()
        .expect("bad_rmut ValueId");
    let bad_rshr = parse_tool_text(&call_tool(
        &mut session,
        &host,
        json!(15),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "RefBuf",
            "op": { "BorrowShared": bad_buf }
        })),
    ))["result"]
        .as_u64()
        .expect("bad_rshr ValueId");
    let _ = call_tool(
        &mut session,
        &host,
        json!(16),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "I64",
            "op": { "BufRead": bad_rshr }
        })),
    );
    let _ = call_tool(
        &mut session,
        &host,
        json!(17),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "I64",
            "op": {
                "CallCap": {
                    "cap": "vault.accumulate",
                    "args": [bad_rmut, bad_x]
                }
            }
        })),
    );
    let _ = call_tool(
        &mut session,
        &host,
        json!(18),
        "set_terminator",
        Some(json!({
            "block": 0,
            "terminator": { "Return": bad_x }
        })),
    );

    let bad_commit = call_tool(&mut session, &host, json!(19), "commit", Some(json!({})));
    assert!(
        bad_commit.get("error").is_none(),
        "verifier rejection must be a tool result, not a JSON-RPC protocol error"
    );
    assert!(bad_commit.get("result").is_some());
    assert_eq!(bad_commit["result"]["isError"], true);
    let bad_commit_data = parse_tool_text(&bad_commit);
    assert_eq!(bad_commit_data["status"], "verify_rejected");
    assert!(bad_commit_data["error"]["ConflictingBorrow"].is_object());

    // Active revision 1 must remain completely uncorrupted.
    let exec_after_reject = call_tool(
        &mut session,
        &host,
        json!(20),
        "execute",
        Some(json!({ "args": [40] })),
    );
    assert_eq!(exec_after_reject["result"]["isError"], false);
    let exec_after_data = parse_tool_text(&exec_after_reject);
    assert_eq!(exec_after_data["outcome"]["return_value"], 42);
    assert_eq!(exec_after_data["outcome"]["live_buffers_remaining"], 0);

    // 5. Load v2 via load_ir, commit (revision == 2), then run behavioral_diff ({}) and project.
    let (mut v2_func, v2_entry, v2_params) = IrFunc::new("vault_add_ten", vec![Ty::I64], Ty::I64);
    let v2_buf = v2_func
        .append_inst(v2_entry, Some(Ty::OwnedBuf), Op::AllocBuf(v2_params[0]))
        .expect("AllocBuf result");
    let ten = v2_func
        .append_inst(v2_entry, Some(Ty::I64), Op::ConstI64(10))
        .expect("ConstI64 result");
    let v2_rmut = v2_func
        .append_inst(v2_entry, Some(Ty::RefMutBuf), Op::BorrowMut(v2_buf))
        .expect("BorrowMut result");
    let _ = v2_func.append_inst(
        v2_entry,
        Some(Ty::I64),
        Op::CallCap {
            cap: "vault.accumulate".to_string(),
            args: vec![v2_rmut, ten],
        },
    );
    let v2_rshr = v2_func
        .append_inst(v2_entry, Some(Ty::RefBuf), Op::BorrowShared(v2_buf))
        .expect("BorrowShared result");
    let inspected = v2_func
        .append_inst(
            v2_entry,
            Some(Ty::I64),
            Op::CallCap {
                cap: "vault.inspect".to_string(),
                args: vec![v2_rshr],
            },
        )
        .expect("CallCap vault.inspect result");
    v2_func.set_terminator(v2_entry, Terminator::Return(inspected));

    let load_resp = call_tool(
        &mut session,
        &host,
        json!(21),
        "load_ir",
        Some(json!({ "func": v2_func })),
    );
    assert_eq!(load_resp["result"]["isError"], false);
    assert_eq!(parse_tool_text(&load_resp)["status"], "ir_loaded");

    let commit_v2 = call_tool(&mut session, &host, json!(22), "commit", Some(json!({})));
    assert_eq!(commit_v2["result"]["isError"], false);
    let commit_v2_data = parse_tool_text(&commit_v2);
    assert_eq!(commit_v2_data["status"], "committed");
    assert_eq!(commit_v2_data["revision"], 2);

    let diff_resp = call_tool(
        &mut session,
        &host,
        json!(23),
        "behavioral_diff",
        Some(json!({})),
    );
    assert_eq!(diff_resp["result"]["isError"], false);
    let diff_data = parse_tool_text(&diff_resp);
    assert_eq!(diff_data["status"], "diff_completed");
    assert!(diff_data["report"].is_object());

    let project_resp = call_tool(
        &mut session,
        &host,
        json!(24),
        "project",
        Some(json!({ "target": "active" })),
    );
    assert_eq!(project_resp["result"]["isError"], false);
    let project_data = parse_tool_text(&project_resp);
    assert_eq!(project_data["status"], "projected");
    assert!(
        !project_data["pseudocode"]
            .as_str()
            .expect("pseudocode string")
            .is_empty()
    );
    assert!(
        project_data["dot"]
            .as_str()
            .expect("dot string")
            .contains("digraph")
    );
}

// ============================================================================
// 4. JSON-RPC 2.0 Error Codes and Oversized Line Recovery
// ============================================================================

#[test]
fn mcp_jsonrpc_error_codes_and_oversized_recovery() {
    let mut session = AgentSession::new(CapabilityManifest::default());
    let host = HostBindings::new();

    // Invalid UTF-8 bytes -> -32700, id: null.
    let bad_utf8 = send_raw(&mut session, &host, &[0xff, 0xfe, 0xfd])
        .expect("invalid UTF-8 must return parse error");
    assert_eq!(bad_utf8["error"]["code"], -32700);
    assert_eq!(bad_utf8["id"], Value::Null);

    // Malformed JSON -> -32700, id: null.
    let bad_json =
        send_raw(&mut session, &host, b"{bad").expect("malformed JSON must return parse error");
    assert_eq!(bad_json["error"]["code"], -32700);
    assert_eq!(bad_json["id"], Value::Null);

    // JSON batch array -> -32600, id: null.
    let batch = send_raw(
        &mut session,
        &host,
        br#"[{"jsonrpc":"2.0","id":1,"method":"ping"}]"#,
    )
    .expect("batch array must return invalid request");
    assert_eq!(batch["error"]["code"], -32600);
    assert_eq!(batch["id"], Value::Null);

    // Missing or wrong jsonrpc version -> -32600.
    let missing_ver = send_json(&mut session, &host, &json!({ "id": 1, "method": "ping" }));
    assert_eq!(missing_ver["error"]["code"], -32600);

    let wrong_ver = send_json(
        &mut session,
        &host,
        &json!({ "jsonrpc": "1.0", "id": 2, "method": "ping" }),
    );
    assert_eq!(wrong_ver["error"]["code"], -32600);

    // Invalid id values (null, float, bool, array, object) -> -32600, id: null.
    for invalid_id in [Value::Null, json!(1.5), json!(true), json!([]), json!({})] {
        let resp = send_json(
            &mut session,
            &host,
            &json!({
                "jsonrpc": "2.0",
                "id": invalid_id,
                "method": "ping"
            }),
        );
        assert_eq!(
            resp["error"]["code"], -32600,
            "invalid id `{invalid_id}` must yield -32600"
        );
        assert_eq!(resp["id"], Value::Null);
    }

    // Unknown method -> -32601 with echoed id.
    let unknown_method = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": "unk-1",
            "method": "resources/list"
        }),
    );
    assert_eq!(unknown_method["id"], "unk-1");
    assert_eq!(unknown_method["error"]["code"], -32601);

    // Malformed tools/call arguments (array instead of object) -> -32602 with echoed id.
    let bad_tool_call = send_json(
        &mut session,
        &host,
        &json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "get_manifest",
                "arguments": [1, 2, 3]
            }
        }),
    );
    assert_eq!(bad_tool_call["id"], 42);
    assert_eq!(bad_tool_call["error"]["code"], -32602);

    // Malformed Op inside append_inst -> tool result with isError: true and status: invalid_tool_arguments.
    let _ = call_tool(
        &mut session,
        &host,
        json!(43),
        "begin_function",
        Some(json!({ "name": "f", "params": ["I64"], "ret_ty": "I64" })),
    );
    let bad_op = call_tool(
        &mut session,
        &host,
        json!(44),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "I64",
            "op": { "NotARealOp": 123 }
        })),
    );
    assert!(bad_op.get("error").is_none());
    assert_eq!(bad_op["result"]["isError"], true);
    assert_eq!(parse_tool_text(&bad_op)["status"], "invalid_tool_arguments");

    // Oversized line recovery via run_stdio_with_io:
    // Line 1 (> MAX_MCP_MESSAGE_BYTES) -> -32600 (id: null)
    // Line 2 (valid ping) -> {} (id: "after-oversize")
    let mut input = vec![b'a'; MAX_MCP_MESSAGE_BYTES + 128];
    input.push(b'\n');
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":"after-oversize","method":"ping"}"#);
    input.push(b'\n');

    let mut reader = Cursor::new(input);
    let mut output = Vec::new();
    run_stdio_with_io(&mut reader, &mut output, &mut session, &host)
        .expect("run_stdio_with_io should recover from oversized line");

    let out_str = String::from_utf8(output).expect("stdout must be valid UTF-8");
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "expected exactly 2 JSON-RPC response lines, got: {lines:?}"
    );

    let line1: Value = serde_json::from_str(lines[0]).expect("line 1 must be valid JSON");
    assert_eq!(line1["jsonrpc"], "2.0");
    assert_eq!(line1["id"], Value::Null);
    assert_eq!(line1["error"]["code"], -32600);

    let line2: Value = serde_json::from_str(lines[1]).expect("line 2 must be valid JSON");
    assert_eq!(line2["jsonrpc"], "2.0");
    assert_eq!(line2["id"], "after-oversize");
    assert_eq!(line2["result"], json!({}));
}

// ============================================================================
// 5. CLI Binary Subprocess Stdio Roundtrip & Flag Conflict Checks
// ============================================================================

#[test]
fn mcp_cli_binary_subprocess_stdio_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_agent-native-compiler");

    let mut child = Command::new(bin)
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn agent-native-compiler --mcp");

    let messages = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "cli-e2e", "version": "0.1.0" }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "begin_function",
                "arguments": {
                    "name": "add_one",
                    "params": ["I64"],
                    "ret_ty": "I64"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "append_inst",
                "arguments": {
                    "block": 0,
                    "result_ty": "I64",
                    "op": { "ConstI64": 1 }
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "append_inst",
                "arguments": {
                    "block": 0,
                    "result_ty": "I64",
                    "op": { "Add": [0, 1] }
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "set_terminator",
                "arguments": {
                    "block": 0,
                    "terminator": { "Return": 2 }
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "commit",
                "arguments": {}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": { "args": [41] }
            }
        }),
    ];

    {
        let mut stdin = child.stdin.take().expect("stdin must be piped");
        for msg in &messages {
            let line = serde_json::to_string(msg).expect("message must serialize");
            writeln!(stdin, "{line}").expect("failed to write request to stdin");
        }
        stdin.flush().expect("failed to flush stdin");
    }

    let output = child
        .wait_with_output()
        .expect("failed to wait for --mcp subprocess");
    assert!(
        output.status.success(),
        "expected exit code 0, got {:?}, stderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "expected empty stderr, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_str = String::from_utf8(output.stdout).expect("stdout must be valid UTF-8");
    let lines: Vec<&str> = stdout_str.lines().collect();
    assert_eq!(
        lines.len(),
        7,
        "expected exactly 7 responses (zero reply to notification), got {}: {lines:?}",
        lines.len()
    );

    let mut responses = Vec::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        let parsed: Value = serde_json::from_str(line)
            .unwrap_or_else(|err| panic!("stdout line {idx} is not valid JSON ({err}): {line}"));
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], json!(idx + 1));
        assert!(
            parsed.get("error").is_none(),
            "unexpected JSON-RPC error on line {idx}: {parsed}"
        );
        responses.push(parsed);
    }

    assert_eq!(
        responses[0]["result"]["protocolVersion"],
        LATEST_PROTOCOL_VERSION
    );
    assert_eq!(responses[5]["result"]["isError"], false);
    assert_eq!(responses[6]["result"]["isError"], false);
    let exec_data = parse_tool_text(&responses[6]);
    assert_eq!(exec_data["status"], "executed");
    assert_eq!(exec_data["outcome"]["return_value"], 42);
    assert_eq!(exec_data["outcome"]["live_buffers_remaining"], 0);

    // Conflicting CLI mode flags must exit with status code 2.
    for conflicting_args in [
        vec!["--mcp", "--json-rpc"],
        vec!["--mcp", "--dot"],
        vec!["--arcade"],
        vec!["--project-file", "dummy.json", "--mcp"],
        vec!["--run-window", "dummy.json", "--dot"],
    ] {
        let conflict_out = Command::new(bin)
            .args(&conflicting_args)
            .output()
            .expect("failed to execute binary with conflicting flags");
        assert_eq!(
            conflict_out.status.code(),
            Some(2),
            "expected exit code 2 for {conflicting_args:?}"
        );
    }
}

#[test]
fn mcp_scalar_ops_and_export_ir_roundtrip() {
    let mut session = AgentSession::new(vault_manifest());
    let host = vault_host();

    // Build a function using Div, Rem, BitAnd, Select, and OwnedBuf (to prove export_ir strips synthesized drops).
    let begin = call_tool(
        &mut session,
        &host,
        json!(1),
        "begin_function",
        Some(json!({
            "name": "scalar_roundtrip",
            "params": ["I64", "I64"],
            "ret_ty": "I64"
        })),
    );
    assert_eq!(begin["result"]["isError"], false);

    // v2 = Div(v0, v1)
    let r = call_tool(
        &mut session,
        &host,
        json!(2),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "I64", "op": { "Div": [0, 1] } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v3 = Rem(v0, v1)
    let r = call_tool(
        &mut session,
        &host,
        json!(3),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "I64", "op": { "Rem": [0, 1] } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v4 = BitAnd(v2, v3)
    let r = call_tool(
        &mut session,
        &host,
        json!(4),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "I64", "op": { "BitAnd": [2, 3] } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v5 = ConstI64(0)
    let r = call_tool(
        &mut session,
        &host,
        json!(5),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "I64", "op": { "ConstI64": 0 } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v6 = Gt(v1, v5)
    let r = call_tool(
        &mut session,
        &host,
        json!(6),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "Bool", "op": { "Gt": [1, 5] } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v7 = Select { cond: v6, then_val: v2, else_val: v4 }
    let r = call_tool(
        &mut session,
        &host,
        json!(7),
        "append_inst",
        Some(json!({
            "block": 0,
            "result_ty": "I64",
            "op": { "Select": { "cond": 6, "then_val": 2, "else_val": 4 } }
        })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v8 = AllocBuf(v7) (verifier will synthesize Drop(v8) on commit; export_ir must omit it)
    let r = call_tool(
        &mut session,
        &host,
        json!(8),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "OwnedBuf", "op": { "AllocBuf": 7 } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v9 = BorrowShared(v8)
    let r = call_tool(
        &mut session,
        &host,
        json!(9),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "RefBuf", "op": { "BorrowShared": 8 } })),
    );
    assert_eq!(r["result"]["isError"], false);
    // v10 = BufRead(v9)
    let r = call_tool(
        &mut session,
        &host,
        json!(10),
        "append_inst",
        Some(json!({ "block": 0, "result_ty": "I64", "op": { "BufRead": 9 } })),
    );
    assert_eq!(r["result"]["isError"], false);

    let term = call_tool(
        &mut session,
        &host,
        json!(11),
        "set_terminator",
        Some(json!({ "block": 0, "terminator": { "Return": 10 } })),
    );
    assert_eq!(term["result"]["isError"], false);

    let commit1 = call_tool(&mut session, &host, json!(12), "commit", Some(json!({})));
    assert_eq!(commit1["result"]["isError"], false);
    assert_eq!(parse_tool_text(&commit1)["revision"], 1);

    // Export active IR -> reload via load_ir -> commit again (must not fail with ManualDropForbidden).
    let exported = call_tool(
        &mut session,
        &host,
        json!(13),
        "export_ir",
        Some(json!({ "target": "active" })),
    );
    assert_eq!(exported["result"]["isError"], false);
    let exported_data = parse_tool_text(&exported);
    assert_eq!(exported_data["status"], "ir_exported");
    let func_json = exported_data["func"].clone();

    let reloaded = call_tool(
        &mut session,
        &host,
        json!(14),
        "load_ir",
        Some(json!({ "func": func_json })),
    );
    assert_eq!(reloaded["result"]["isError"], false);
    assert_eq!(parse_tool_text(&reloaded)["status"], "ir_loaded");

    let commit2 = call_tool(&mut session, &host, json!(15), "commit", Some(json!({})));
    assert_eq!(commit2["result"]["isError"], false);
    assert_eq!(parse_tool_text(&commit2)["revision"], 2);

    let exec_pos = call_tool(
        &mut session,
        &host,
        json!(16),
        "execute",
        Some(json!({ "args": [21, 5] })),
    );
    assert_eq!(exec_pos["result"]["isError"], false);
    assert_eq!(parse_tool_text(&exec_pos)["outcome"]["return_value"], 4);

    let exec_zero = call_tool(
        &mut session,
        &host,
        json!(17),
        "execute",
        Some(json!({ "args": [21, 0] })),
    );
    assert_eq!(exec_zero["result"]["isError"], false);
    assert_eq!(parse_tool_text(&exec_zero)["outcome"]["return_value"], 0);
}
