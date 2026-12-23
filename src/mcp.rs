use crate::api::{AgentRequest, AgentResponse, AgentSession, ProjectionTarget};
use crate::ir::{BlockId, IrFunc, Op, Terminator, Ty};
use crate::jit::HostBindings;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};

pub const MAX_MCP_MESSAGE_BYTES: usize = 1_048_576;
pub const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;

const SERVER_INSTRUCTIONS: &str = "\
Workflow for building, verifying, compiling, and running native functions via agent-native-compiler:
1. Call `get_manifest` first to inspect allowed host capabilities, their parameter/return signatures, and the fuel and live-buffer limits.
2. Build an SSA IR function incrementally with `begin_function`, `add_block`, `append_inst`, and `set_terminator`, or load a complete IR graph in one step with `load_ir`.
3. Exact JSON shapes for IR types, ops, and terminators:
   - `Ty`: \"I64\" | \"Bool\" | \"OwnedBuf\" | \"RefBuf\" | \"RefMutBuf\"
   - `Op`: {\"ConstI64\": 1}, {\"ConstBool\": true}, {\"Add\": [0, 1]}, {\"Sub\": [0, 1]}, {\"Mul\": [0, 1]}, {\"Div\": [0, 1]}, {\"Rem\": [0, 1]}, {\"BitAnd\": [0, 1]}, {\"Select\": {\"cond\": 0, \"then_val\": 1, \"else_val\": 2}}, {\"Eq\": [0, 1]}, {\"Lt\": [0, 1]}, {\"Gt\": [0, 1]}, {\"AllocBuf\": 0}, {\"Move\": 0}, {\"BorrowShared\": 0}, {\"BorrowMut\": 0}, {\"BufRead\": 0}, {\"BufWrite\": {\"buf\": 0, \"val\": 1}}, {\"CallCap\": {\"cap\": \"log.i64\", \"args\": [0]}}. Do NOT emit `Drop` manually; the verifier synthesizes drops automatically and rejects manual `Drop` instructions.
   - `Terminator`: {\"Return\": 0}, {\"Jump\": {\"target\": 1, \"args\": []}}, {\"Branch\": {\"cond\": 0, \"then_target\": 1, \"then_args\": [], \"else_target\": 2, \"else_args\": []}}.
4. Call `commit` to run the MIR/Polonius-style ownership and borrow verifier and compile to native machine code with Cranelift JIT. Verification failures return a structured `VerifyError` without replacing the currently active revision.
5. Use `execute` to run the active revision with i64 arguments, `project` to render human-readable pseudocode and Graphviz DOT for the active or draft function, `export_ir` to retrieve the pre-drop-elaboration IR JSON for the active or draft function, and `behavioral_diff` to compare the previous and active committed revisions.";

#[derive(Debug, PartialEq, Eq)]
pub enum BoundedLine {
    Line(Vec<u8>),
    Oversized,
    Eof,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetManifestArgs {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BeginFunctionArgs {
    name: String,
    params: Vec<Ty>,
    ret_ty: Ty,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddBlockArgs {
    params: Vec<Ty>,
}

fn deserialize_json_or_string<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let val = Value::deserialize(deserializer)?;
    match val {
        Value::String(s) => serde_json::from_str(&s).map_err(serde::de::Error::custom),
        other => serde_json::from_value(other).map_err(serde::de::Error::custom),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AppendInstArgs {
    block: BlockId,
    #[serde(default)]
    result_ty: Option<Ty>,
    #[serde(deserialize_with = "deserialize_json_or_string")]
    op: Op,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetTerminatorArgs {
    block: BlockId,
    #[serde(deserialize_with = "deserialize_json_or_string")]
    terminator: Terminator,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadIrArgs {
    #[serde(deserialize_with = "deserialize_json_or_string")]
    func: IrFunc,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommitArgs {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecuteArgs {
    args: Vec<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectArgs {
    #[serde(default)]
    target: Option<ProjectionTarget>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportIrArgs {
    #[serde(default)]
    target: Option<ProjectionTarget>,
}

fn default_num_random_cases() -> usize {
    64
}

fn default_seed() -> u64 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BehavioralDiffArgs {
    #[serde(default = "default_num_random_cases")]
    num_random_cases: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

pub fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let limit = (max_bytes as u64).saturating_add(2);
    let n = (&mut *reader).take(limit).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(BoundedLine::Eof);
    }

    let ended_with_lf = buf.last() == Some(&b'\n');
    if ended_with_lf {
        buf.pop();
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }

    if !ended_with_lf {
        let has_more = loop {
            match reader.fill_buf() {
                Ok(available) => break !available.is_empty(),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        };
        if has_more {
            drain_until_lf(reader)?;
            return Ok(BoundedLine::Oversized);
        }
    }

    if buf.len() > max_bytes {
        return Ok(BoundedLine::Oversized);
    }

    Ok(BoundedLine::Line(buf))
}

fn drain_until_lf<R: BufRead>(reader: &mut R) -> io::Result<()> {
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            return Ok(());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(());
        }
        let len = available.len();
        reader.consume(len);
    }
}

fn is_valid_mcp_id(v: &Value) -> bool {
    v.is_string() || v.is_i64() || v.is_u64()
}

fn json_result(id: Value, result: Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    }))
    .expect("JSON-RPC result envelope must serialize")
}

fn json_error(id: Value, code: i64, message: impl Into<String>) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        },
    }))
    .expect("JSON-RPC error envelope must serialize")
}

fn tool_call_result(id: Value, payload: Value, is_error: bool) -> String {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| payload.to_string());
    json_result(
        id,
        json!({
            "content": [
                {
                    "type": "text",
                    "text": text,
                }
            ],
            "structuredContent": payload,
            "isError": is_error,
        }),
    )
}

fn validate_optional_object_params(params: Option<&Value>) -> bool {
    matches!(params, None | Some(Value::Null) | Some(Value::Object(_)))
}

fn handle_initialize(id: Value, params: Option<&Value>) -> String {
    let Some(Value::Object(p)) = params else {
        return json_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: initialize requires a params object",
        );
    };
    let Some(ver) = p.get("protocolVersion").and_then(Value::as_str) else {
        return json_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: protocolVersion must be a non-empty string",
        );
    };
    if ver.is_empty() {
        return json_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: protocolVersion must be a non-empty string",
        );
    }

    let protocol_version = if SUPPORTED_PROTOCOL_VERSIONS.contains(&ver) {
        ver
    } else {
        LATEST_PROTOCOL_VERSION
    };

    json_result(
        id,
        json!({
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "agent-native-compiler",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": SERVER_INSTRUCTIONS,
        }),
    )
}

fn tools_list_value() -> Value {
    let ty_enum = json!(["I64", "Bool", "OwnedBuf", "RefBuf", "RefMutBuf"]);
    let op_description = "\
IR instruction operation object (single-key externally tagged enum). Variants: \
{\"ConstI64\": <i64>}, {\"ConstBool\": <bool>}, \
{\"Add\": [<val_id>, <val_id>]}, {\"Sub\": [<val_id>, <val_id>]}, {\"Mul\": [<val_id>, <val_id>]}, \
{\"Div\": [<val_id>, <val_id>]}, {\"Rem\": [<val_id>, <val_id>]}, {\"BitAnd\": [<val_id>, <val_id>]}, \
{\"Select\": {\"cond\": <val_id>, \"then_val\": <val_id>, \"else_val\": <val_id>}}, \
{\"Eq\": [<val_id>, <val_id>]}, {\"Lt\": [<val_id>, <val_id>]}, {\"Gt\": [<val_id>, <val_id>]}, \
{\"AllocBuf\": <val_id>}, {\"Move\": <val_id>}, \
{\"BorrowShared\": <val_id>}, {\"BorrowMut\": <val_id>}, \
{\"BufRead\": <val_id>}, {\"BufWrite\": {\"buf\": <val_id>, \"val\": <val_id>}}, \
{\"CallCap\": {\"cap\": \"<name>\", \"args\": [<val_id>, ...]}}. \
Do not pass {\"Drop\": <val_id>}; drops are synthesized automatically by the verifier.";

    let terminator_description = "\
Block terminator object (single-key externally tagged enum). Variants: \
{\"Return\": <val_id>}, \
{\"Jump\": {\"target\": <block_id>, \"args\": [<val_id>, ...]}}, \
{\"Branch\": {\"cond\": <val_id>, \"then_target\": <block_id>, \"then_args\": [<val_id>, ...], \"else_target\": <block_id>, \"else_args\": [<val_id>, ...]}}.";

    let ir_func_description = "\
Complete IrFunc JSON object with fields: \
\"name\" (string), \
\"ret_ty\" (\"I64\" | \"Bool\" | \"OwnedBuf\" | \"RefBuf\" | \"RefMutBuf\"), \
\"values\" ([{\"ty\": <Ty>}, ...]), \
\"blocks\" ([{\"params\": [[<val_id>, <Ty>], ...], \"insts\": [{\"result\": <val_id|null>, \"op\": <Op>, \"source_inst\": <u32|null>}, ...], \"terminator\": <Terminator|null>}, ...]).";

    let val_id_schema = json!({
        "type": "integer",
        "minimum": 0
    });
    let block_id_schema = json!({
        "type": "integer",
        "minimum": 0
    });
    let val_pair_schema = json!({
        "type": "array",
        "items": val_id_schema,
        "minItems": 2,
        "maxItems": 2
    });
    let op_schema = json!({
        "type": "object",
        "description": op_description,
        "properties": {
            "ConstI64": { "type": "integer" },
            "ConstBool": { "type": "boolean" },
            "Add": val_pair_schema,
            "Sub": val_pair_schema,
            "Mul": val_pair_schema,
            "Div": val_pair_schema,
            "Rem": val_pair_schema,
            "BitAnd": val_pair_schema,
            "Select": {
                "type": "object",
                "properties": {
                    "cond": val_id_schema,
                    "then_val": val_id_schema,
                    "else_val": val_id_schema
                },
                "required": ["cond", "then_val", "else_val"],
                "additionalProperties": false
            },
            "Eq": val_pair_schema,
            "Lt": val_pair_schema,
            "Gt": val_pair_schema,
            "AllocBuf": val_id_schema,
            "Move": val_id_schema,
            "BorrowShared": val_id_schema,
            "BorrowMut": val_id_schema,
            "BufRead": val_id_schema,
            "BufWrite": {
                "type": "object",
                "properties": {
                    "buf": val_id_schema,
                    "val": val_id_schema
                },
                "required": ["buf", "val"],
                "additionalProperties": false
            },
            "CallCap": {
                "type": "object",
                "properties": {
                    "cap": { "type": "string" },
                    "args": {
                        "type": "array",
                        "items": val_id_schema
                    }
                },
                "required": ["cap", "args"],
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    });
    let terminator_schema = json!({
        "type": "object",
        "description": terminator_description,
        "properties": {
            "Return": val_id_schema,
            "Jump": {
                "type": "object",
                "properties": {
                    "target": block_id_schema,
                    "args": {
                        "type": "array",
                        "items": val_id_schema
                    }
                },
                "required": ["target", "args"],
                "additionalProperties": false
            },
            "Branch": {
                "type": "object",
                "properties": {
                    "cond": val_id_schema,
                    "then_target": block_id_schema,
                    "then_args": {
                        "type": "array",
                        "items": val_id_schema
                    },
                    "else_target": block_id_schema,
                    "else_args": {
                        "type": "array",
                        "items": val_id_schema
                    }
                },
                "required": ["cond", "then_target", "then_args", "else_target", "else_args"],
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    });

    json!({
        "tools": [
            {
                "name": "get_manifest",
                "description": "Inspect the active host capability manifest, including allowed capability names, parameter/return type signatures, max fuel, and max live buffers.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": true
                }
            },
            {
                "name": "begin_function",
                "description": "Start a new draft SSA IR function with an entry block, parameter types, and return type. Replaces any existing uncommitted draft.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Function name."
                        },
                        "params": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ty_enum
                            },
                            "description": "Entry block parameter types (scalar I64 or Bool for JIT entry functions)."
                        },
                        "ret_ty": {
                            "type": "string",
                            "enum": ty_enum,
                            "description": "Function return type (I64 or Bool for JIT entry functions)."
                        }
                    },
                    "required": ["name", "params", "ret_ty"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "add_block",
                "description": "Append a new basic block with the given block parameter types to the current draft function.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "params": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ty_enum
                            },
                            "description": "Types of the SSA block parameters accepted when jumping or branching to this block."
                        }
                    },
                    "required": ["params"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "append_inst",
                "description": "Append an instruction to a basic block in the current draft function.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "block": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Target basic block ID (0 is the entry block)."
                        },
                        "result_ty": {
                            "type": "string",
                            "enum": ty_enum,
                            "description": "Optional result type for value-producing ops; omit for void ops such as BufWrite."
                        },
                        "op": op_schema
                    },
                    "required": ["block", "op"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "set_terminator",
                "description": "Set or replace the control-flow terminator of a basic block in the current draft function.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "block": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Target basic block ID."
                        },
                        "terminator": terminator_schema
                    },
                    "required": ["block", "terminator"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "load_ir",
                "description": "Load a complete IrFunc graph directly into the current draft, replacing any existing draft.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "func": {
                            "type": "object",
                            "description": ir_func_description,
                            "properties": {
                                "name": { "type": "string" },
                                "ret_ty": {
                                    "type": "string",
                                    "enum": ty_enum
                                },
                                "values": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "ty": {
                                                "type": "string",
                                                "enum": ty_enum
                                            }
                                        },
                                        "required": ["ty"],
                                        "additionalProperties": false
                                    }
                                },
                                "blocks": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "insts": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "properties": {
                                                        "op": op_schema
                                                    },
                                                    "required": ["op"]
                                                }
                                            }
                                        },
                                        "required": ["insts"]
                                    }
                                }
                            },
                            "required": ["name", "ret_ty", "values", "blocks"],
                            "additionalProperties": false
                        }
                    },
                    "required": ["func"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "commit",
                "description": "Verify the current draft function (types, dominance, ownership, borrows, drop elaboration, capabilities) and compile it to native machine code via Cranelift JIT. Promotes it to the active revision on success.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "execute",
                "description": "Execute the currently active JIT-compiled function with the supplied i64 arguments and return the execution outcome (return value, fuel consumed, buffer stats, capability call counts).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "args": {
                            "type": "array",
                            "items": {
                                "type": "integer"
                            },
                            "description": "Positional i64 arguments matching the active function's entry parameter count (Bool parameters use 0 for false and non-zero for true)."
                        }
                    },
                    "required": ["args"],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            },
            {
                "name": "project",
                "description": "Render human-readable pseudocode and a Graphviz DOT CFG projection for either the active committed revision or the current draft.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": ["active", "draft"],
                            "description": "Which function to project: \"active\" (default) or \"draft\"."
                        }
                    },
                    "required": [],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": true
                }
            },
            {
                "name": "export_ir",
                "description": "Export the raw (pre-drop-elaboration) IrFunc JSON graph for either the active committed revision or the current draft so it can be persisted or reloaded via load_ir.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": ["active", "draft"],
                            "description": "Which function to export: \"active\" (default) or \"draft\"."
                        }
                    },
                    "required": [],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": true,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                }
            },
            {
                "name": "behavioral_diff",
                "description": "Run differential testing between the previous and active committed revisions over boundary inputs and deterministic random cases.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "num_random_cases": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Number of deterministic random test cases to execute (default: 64, capped by server limit)."
                        },
                        "seed": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "PRNG seed for reproducible random inputs (default: 1)."
                        }
                    },
                    "required": [],
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": false
                }
            }
        ]
    })
}

fn parse_tool_request(name: &str, arguments: Value) -> Result<Result<AgentRequest, String>, ()> {
    match name {
        "get_manifest" => match serde_json::from_value::<GetManifestArgs>(arguments) {
            Ok(GetManifestArgs {}) => Ok(Ok(AgentRequest::GetManifest)),
            Err(err) => Ok(Err(err.to_string())),
        },
        "begin_function" => match serde_json::from_value::<BeginFunctionArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::BeginFunction {
                name: a.name,
                params: a.params,
                ret_ty: a.ret_ty,
            })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "add_block" => match serde_json::from_value::<AddBlockArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::AddBlock { params: a.params })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "append_inst" => match serde_json::from_value::<AppendInstArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::AppendInst {
                block: a.block,
                result_ty: a.result_ty,
                op: a.op,
            })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "set_terminator" => match serde_json::from_value::<SetTerminatorArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::SetTerminator {
                block: a.block,
                terminator: a.terminator,
            })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "load_ir" => match serde_json::from_value::<LoadIrArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::LoadIr { func: a.func })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "commit" => match serde_json::from_value::<CommitArgs>(arguments) {
            Ok(CommitArgs {}) => Ok(Ok(AgentRequest::Commit)),
            Err(err) => Ok(Err(err.to_string())),
        },
        "execute" => match serde_json::from_value::<ExecuteArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::Execute { args: a.args })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "project" => match serde_json::from_value::<ProjectArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::Project { target: a.target })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "export_ir" => match serde_json::from_value::<ExportIrArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::ExportIr { target: a.target })),
            Err(err) => Ok(Err(err.to_string())),
        },
        "behavioral_diff" => match serde_json::from_value::<BehavioralDiffArgs>(arguments) {
            Ok(a) => Ok(Ok(AgentRequest::BehavioralDiff {
                num_random_cases: a.num_random_cases,
                seed: a.seed,
            })),
            Err(err) => Ok(Err(err.to_string())),
        },
        _ => Err(()),
    }
}

fn handle_tools_call(
    id: Value,
    params: Option<&Value>,
    session: &mut AgentSession,
    host: &HostBindings,
) -> String {
    let Some(Value::Object(p)) = params else {
        return json_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: tools/call requires a params object",
        );
    };
    let Some(name) = p.get("name").and_then(Value::as_str) else {
        return json_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: tool name must be a string",
        );
    };
    let arguments = match p.get("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::Object(obj)) => Value::Object(obj.clone()),
        Some(_) => {
            return json_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: arguments must be a JSON object",
            );
        }
    };

    let agent_req = match parse_tool_request(name, arguments) {
        Err(()) => {
            return json_error(id, JSONRPC_INVALID_PARAMS, format!("Unknown tool: {name}"));
        }
        Ok(Err(message)) => {
            let err_val = json!({
                "status": "invalid_tool_arguments",
                "tool": name,
                "message": message,
            });
            return tool_call_result(id, err_val, true);
        }
        Ok(Ok(req)) => req,
    };

    match catch_unwind(AssertUnwindSafe(|| session.handle(agent_req, host))) {
        Ok(resp) => {
            let is_error = matches!(
                resp,
                AgentResponse::VerifyRejected { .. }
                    | AgentResponse::RuntimeFailed { .. }
                    | AgentResponse::ProtocolError { .. }
            );
            let structured = serde_json::to_value(&resp).unwrap_or_else(|err| {
                json!({
                    "status": "internal_error",
                    "message": format!("failed to serialize tool response: {err}"),
                })
            });
            tool_call_result(id, structured, is_error)
        }
        Err(_) => {
            let panic_val = json!({
                "status": "internal_error",
                "message": "tool execution panicked",
            });
            tool_call_result(id, panic_val, true)
        }
    }
}

pub fn handle_mcp_line(
    raw_line: &[u8],
    session: &mut AgentSession,
    host: &HostBindings,
) -> Option<String> {
    if raw_line.iter().all(|b| b.is_ascii_whitespace()) {
        return None;
    }

    let line = match std::str::from_utf8(raw_line) {
        Ok(s) => s,
        Err(err) => {
            return Some(json_error(
                Value::Null,
                JSONRPC_PARSE_ERROR,
                format!("Parse error: invalid UTF-8: {err}"),
            ));
        }
    };

    let value: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(err) => {
            return Some(json_error(
                Value::Null,
                JSONRPC_PARSE_ERROR,
                format!("Parse error: invalid JSON: {err}"),
            ));
        }
    };

    let Value::Object(map) = value else {
        return Some(json_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: JSON-RPC message must be a JSON object",
        ));
    };

    let echoed_id = map
        .get("id")
        .filter(|v| is_valid_mcp_id(v))
        .cloned()
        .unwrap_or(Value::Null);

    match map.get("jsonrpc") {
        Some(Value::String(ver)) if ver == "2.0" => {}
        _ => {
            return Some(json_error(
                echoed_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: jsonrpc version must be \"2.0\"",
            ));
        }
    }

    if !map.contains_key("method") {
        if map.contains_key("id")
            && (map.contains_key("result") || map.contains_key("error"))
            && !map.contains_key("params")
        {
            return None;
        }
        return Some(json_error(
            echoed_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: missing method",
        ));
    }

    let Some(method) = map.get("method").and_then(Value::as_str) else {
        return Some(json_error(
            echoed_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: method must be a string",
        ));
    };

    let raw_id = map.get("id")?;

    if !is_valid_mcp_id(raw_id) {
        return Some(json_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: id must be a string or integer",
        ));
    }

    let id = raw_id.clone();
    let params = map.get("params");

    let response = match method {
        "initialize" => handle_initialize(id, params),
        "ping" => {
            if !validate_optional_object_params(params) {
                json_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: ping params must be an object or null",
                )
            } else {
                json_result(id, json!({}))
            }
        }
        "tools/list" => {
            if !validate_optional_object_params(params) {
                json_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: tools/list params must be an object or null",
                )
            } else {
                json_result(id, tools_list_value())
            }
        }
        "tools/call" => handle_tools_call(id, params, session, host),
        _ => json_error(
            id,
            JSONRPC_METHOD_NOT_FOUND,
            format!("Method not found: {method}"),
        ),
    };

    Some(response)
}

pub fn run_stdio_with_io<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    session: &mut AgentSession,
    host: &HostBindings,
) -> io::Result<()> {
    loop {
        match read_bounded_line(reader, MAX_MCP_MESSAGE_BYTES)? {
            BoundedLine::Eof => return Ok(()),
            BoundedLine::Oversized => {
                writeln!(
                    writer,
                    r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32600,"message":"Invalid Request: message exceeds maximum size of {MAX_MCP_MESSAGE_BYTES} bytes"}}}}"#
                )?;
                writer.flush()?;
            }
            BoundedLine::Line(bytes) => {
                if let Some(resp) = handle_mcp_line(&bytes, session, host) {
                    writeln!(writer, "{resp}")?;
                    writer.flush()?;
                }
            }
        }
    }
}

pub fn run_stdio(session: &mut AgentSession, host: &HostBindings) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_stdio_with_io(&mut reader, &mut writer, session, host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CapabilityManifest;
    use std::io::Cursor;

    #[test]
    fn read_bounded_line_handles_lf_crlf_and_eof_without_lf() {
        let mut cursor = Cursor::new(b"hello\nworld\r\nfinal".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 16).unwrap(),
            BoundedLine::Line(b"hello".to_vec())
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 16).unwrap(),
            BoundedLine::Line(b"world".to_vec())
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 16).unwrap(),
            BoundedLine::Line(b"final".to_vec())
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 16).unwrap(),
            BoundedLine::Eof
        );
    }

    #[test]
    fn read_bounded_line_exact_max_bytes_with_crlf() {
        let mut cursor = Cursor::new(b"abcd\r\nnext\n".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Line(b"abcd".to_vec())
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Line(b"next".to_vec())
        );
        assert_eq!(read_bounded_line(&mut cursor, 4).unwrap(), BoundedLine::Eof);
    }

    #[test]
    fn read_bounded_line_oversized_drains_and_recovers_next_line() {
        // Case 1: max_bytes + 1 followed by \n (fits in take(max_bytes + 2) but exceeds max_bytes).
        let mut cursor = Cursor::new(b"abcde\nok\n".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Oversized
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Line(b"ok".to_vec())
        );

        // Case 2: way over max_bytes + 2, must drain remainder up to \n and recover.
        let mut cursor = Cursor::new(b"0123456789abcdef\ngood\r\n".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Oversized
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Line(b"good".to_vec())
        );
        assert_eq!(read_bounded_line(&mut cursor, 4).unwrap(), BoundedLine::Eof);

        // Case 3: max_bytes + 1 followed by \r\n (splits across take boundary).
        let mut cursor = Cursor::new(b"abcde\r\nyes\n".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Oversized
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Line(b"yes".to_vec())
        );

        // Case 4: oversized final line with no trailing \n.
        let mut cursor = Cursor::new(b"abcde".as_slice());
        assert_eq!(
            read_bounded_line(&mut cursor, 4).unwrap(),
            BoundedLine::Oversized
        );
        assert_eq!(read_bounded_line(&mut cursor, 4).unwrap(), BoundedLine::Eof);
    }

    #[test]
    fn handle_mcp_line_basic_protocol_smoke() {
        let mut session = AgentSession::new(CapabilityManifest::default());
        let host = HostBindings::new();

        // Whitespace-only line ignored.
        assert_eq!(handle_mcp_line(b"   \t  ", &mut session, &host), None);

        // Notification ignored.
        assert_eq!(
            handle_mcp_line(
                br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                &mut session,
                &host
            ),
            None
        );

        // Client response dropped silently.
        assert_eq!(
            handle_mcp_line(
                br#"{"jsonrpc":"2.0","id":1,"result":{}}"#,
                &mut session,
                &host
            ),
            None
        );

        // Initialize negotiates supported version and falls back for unknown versions.
        let resp: Value = serde_json::from_str(
            &handle_mcp_line(
                br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#,
                &mut session,
                &host,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");

        let resp_fallback: Value = serde_json::from_str(
            &handle_mcp_line(
                br#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2099-01-01"}}"#,
                &mut session,
                &host,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            resp_fallback["result"]["protocolVersion"],
            LATEST_PROTOCOL_VERSION
        );

        // Unknown tool (including set_manifest) returns -32602.
        let resp_unknown: Value = serde_json::from_str(
            &handle_mcp_line(
                br#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"set_manifest","arguments":{}}}"#,
                &mut session,
                &host,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(resp_unknown["error"]["code"], JSONRPC_INVALID_PARAMS);

        // Invalid tool arguments return isError: true inside result (not JSON-RPC error).
        let resp_bad_args: Value = serde_json::from_str(
            &handle_mcp_line(
                br#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_manifest","arguments":{"unexpected":true}}}"#,
                &mut session,
                &host,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(resp_bad_args["result"]["isError"], true);
        assert_eq!(
            resp_bad_args["result"]["structuredContent"]["status"],
            "invalid_tool_arguments"
        );
    }
}
