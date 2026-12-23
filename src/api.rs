use crate::diff::{self, BehavioralDiffReport};
use crate::ir::{BlockId, CapSig, CapabilityManifest, IrFunc, Op, Terminator, Ty, ValueId};
use crate::jit::{CompiledFunc, HostBindings};
use crate::projection;
use crate::verify;
use crate::{ExecOutcome, RuntimeError, VerifyError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_DRAFT_BLOCKS: usize = 1_024;
const MAX_DRAFT_VALUES: usize = 16_384;
const MAX_DRAFT_INSTS_PER_BLOCK: usize = 4_096;
const MAX_DIFF_RANDOM_CASES: usize = 1_024;

pub fn validate_ir_limits(func: &IrFunc) -> Result<(), String> {
    if func.blocks.len() > MAX_DRAFT_BLOCKS
        || func.values.len() > MAX_DRAFT_VALUES
        || func
            .blocks
            .iter()
            .any(|b| b.insts.len() > MAX_DRAFT_INSTS_PER_BLOCK)
    {
        return Err(format!(
            "IR size ({} blocks, {} values) exceeds draft limits ({MAX_DRAFT_BLOCKS} blocks, {MAX_DRAFT_VALUES} values, {MAX_DRAFT_INSTS_PER_BLOCK} insts/block)",
            func.blocks.len(),
            func.values.len()
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionTarget {
    Active,
    Draft,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum AgentRequest {
    GetManifest,
    BeginFunction {
        name: String,
        params: Vec<Ty>,
        ret_ty: Ty,
    },
    AddBlock {
        params: Vec<Ty>,
    },
    AppendInst {
        block: BlockId,
        result_ty: Option<Ty>,
        op: Op,
    },
    SetTerminator {
        block: BlockId,
        terminator: Terminator,
    },
    LoadIr {
        func: IrFunc,
    },
    Commit,
    Execute {
        args: Vec<i64>,
    },
    Project {
        target: Option<ProjectionTarget>,
    },
    ExportIr {
        target: Option<ProjectionTarget>,
    },
    BehavioralDiff {
        num_random_cases: usize,
        seed: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AgentResponse {
    ManifestInfo {
        capabilities: Vec<String>,
        signatures: BTreeMap<String, CapSig>,
        max_fuel: u64,
        max_live_buffers: usize,
    },
    FunctionBegun {
        entry_block: BlockId,
        param_values: Vec<ValueId>,
    },
    BlockAdded {
        block: BlockId,
        param_values: Vec<ValueId>,
    },
    InstAppended {
        result: Option<ValueId>,
        inst_index: u32,
    },
    TerminatorSet {
        block: BlockId,
    },
    IrLoaded {
        name: String,
        blocks: usize,
        values: usize,
    },
    Committed {
        revision: u64,
        verified_pseudocode: String,
        dot: String,
    },
    VerifyRejected {
        error: VerifyError,
    },
    Executed {
        outcome: ExecOutcome,
    },
    RuntimeFailed {
        error: RuntimeError,
    },
    Projected {
        pseudocode: String,
        dot: String,
    },
    IrExported {
        func: IrFunc,
    },
    DiffCompleted {
        report: BehavioralDiffReport,
    },
    ProtocolError {
        message: String,
    },
}

pub struct AgentSession {
    manifest: CapabilityManifest,
    draft: Option<IrFunc>,
    active: Option<CompiledFunc>,
    previous: Option<CompiledFunc>,
    revision: u64,
}

impl AgentSession {
    pub fn new(manifest: CapabilityManifest) -> Self {
        Self {
            manifest,
            draft: None,
            active: None,
            previous: None,
            revision: 0,
        }
    }

    /// Host-only privilege boundary: updates the capability manifest approved by a human operator.
    /// Agents communicating over `AgentRequest` / `handle_json` can inspect (`GetManifest`) but
    /// never modify this manifest.
    pub fn set_manifest(&mut self, manifest: CapabilityManifest) {
        self.manifest = manifest;
    }

    pub fn manifest(&self) -> &CapabilityManifest {
        &self.manifest
    }

    pub fn handle(&mut self, req: AgentRequest, host: &HostBindings) -> AgentResponse {
        match req {
            AgentRequest::GetManifest => AgentResponse::ManifestInfo {
                capabilities: self.manifest.capabilities.keys().cloned().collect(),
                signatures: self.manifest.capabilities.clone(),
                max_fuel: self.manifest.max_fuel,
                max_live_buffers: self.manifest.max_live_buffers,
            },
            AgentRequest::BeginFunction {
                name,
                params,
                ret_ty,
            } => {
                if params.len() > MAX_DRAFT_VALUES {
                    return AgentResponse::ProtocolError {
                        message: format!(
                            "parameter count {} exceeds limit {}",
                            params.len(),
                            MAX_DRAFT_VALUES
                        ),
                    };
                }
                let (func, entry_block, param_values) = IrFunc::new(name, params, ret_ty);
                self.draft = Some(func);
                AgentResponse::FunctionBegun {
                    entry_block,
                    param_values,
                }
            }
            AgentRequest::AddBlock { params } => {
                let Some(draft) = self.draft.as_mut() else {
                    return AgentResponse::ProtocolError {
                        message:
                            "no draft function in progress; call begin_function or load_ir first"
                                .into(),
                    };
                };
                if draft.blocks.len() >= MAX_DRAFT_BLOCKS {
                    return AgentResponse::ProtocolError {
                        message: format!("draft block limit ({MAX_DRAFT_BLOCKS}) exceeded"),
                    };
                }
                if draft.values.len().saturating_add(params.len()) > MAX_DRAFT_VALUES {
                    return AgentResponse::ProtocolError {
                        message: format!("draft value limit ({MAX_DRAFT_VALUES}) exceeded"),
                    };
                }
                let (block, param_values) = draft.add_block(params);
                AgentResponse::BlockAdded {
                    block,
                    param_values,
                }
            }
            AgentRequest::AppendInst {
                block,
                result_ty,
                op,
            } => {
                let Some(draft) = self.draft.as_mut() else {
                    return AgentResponse::ProtocolError {
                        message:
                            "no draft function in progress; call begin_function or load_ir first"
                                .into(),
                    };
                };
                if result_ty.is_some() && draft.values.len() >= MAX_DRAFT_VALUES {
                    return AgentResponse::ProtocolError {
                        message: format!("draft value limit ({MAX_DRAFT_VALUES}) exceeded"),
                    };
                }
                let block_idx = block.0 as usize;
                if block_idx >= draft.blocks.len() {
                    return AgentResponse::ProtocolError {
                        message: format!(
                            "block id {} is out of bounds (draft has {} block(s))",
                            block.0,
                            draft.blocks.len()
                        ),
                    };
                }
                if draft.blocks[block_idx].insts.len() >= MAX_DRAFT_INSTS_PER_BLOCK {
                    return AgentResponse::ProtocolError {
                        message: format!(
                            "draft block instruction limit ({MAX_DRAFT_INSTS_PER_BLOCK}) exceeded"
                        ),
                    };
                }
                let inst_index = draft.blocks[block_idx].insts.len() as u32;
                let result = draft.append_inst(block, result_ty, op);
                AgentResponse::InstAppended { result, inst_index }
            }
            AgentRequest::SetTerminator { block, terminator } => {
                let Some(draft) = self.draft.as_mut() else {
                    return AgentResponse::ProtocolError {
                        message:
                            "no draft function in progress; call begin_function or load_ir first"
                                .into(),
                    };
                };
                let block_idx = block.0 as usize;
                if block_idx >= draft.blocks.len() {
                    return AgentResponse::ProtocolError {
                        message: format!(
                            "block id {} is out of bounds (draft has {} block(s))",
                            block.0,
                            draft.blocks.len()
                        ),
                    };
                }
                draft.set_terminator(block, terminator);
                AgentResponse::TerminatorSet { block }
            }
            AgentRequest::LoadIr { func } => {
                if let Err(message) = validate_ir_limits(&func) {
                    return AgentResponse::ProtocolError { message };
                }
                let name = func.name.clone();
                let blocks = func.blocks.len();
                let values = func.values.len();
                self.draft = Some(func);
                AgentResponse::IrLoaded {
                    name,
                    blocks,
                    values,
                }
            }
            AgentRequest::Commit => {
                let Some(draft) = self.draft.as_ref() else {
                    return AgentResponse::ProtocolError {
                        message: "no draft function to commit".into(),
                    };
                };
                let verified = match verify::verify(draft, &self.manifest) {
                    Ok(v) => v,
                    Err(error) => return AgentResponse::VerifyRejected { error },
                };
                let compiled = match CompiledFunc::compile(&verified) {
                    Ok(c) => c,
                    Err(error) => return AgentResponse::RuntimeFailed { error },
                };
                let verified_pseudocode = projection::render_verified_pseudocode(&verified);
                let dot = projection::render_dot(verified.ir());
                self.previous = self.active.take();
                self.active = Some(compiled);
                self.revision += 1;
                AgentResponse::Committed {
                    revision: self.revision,
                    verified_pseudocode,
                    dot,
                }
            }
            AgentRequest::Execute { args } => {
                let Some(active) = self.active.as_ref() else {
                    return AgentResponse::ProtocolError {
                        message: "no committed active function to execute".into(),
                    };
                };
                let restore = host.snapshot();
                match active.call(&args, host) {
                    Ok(outcome) => AgentResponse::Executed { outcome },
                    Err(error) => {
                        if let Some(restore) = restore {
                            restore();
                        }
                        AgentResponse::RuntimeFailed { error }
                    }
                }
            }
            AgentRequest::Project { target } => match target.unwrap_or(ProjectionTarget::Active) {
                ProjectionTarget::Active => {
                    let Some(active) = self.active.as_ref() else {
                        return AgentResponse::ProtocolError {
                            message: "no committed active function to project".into(),
                        };
                    };
                    let verified = active.verified();
                    AgentResponse::Projected {
                        pseudocode: projection::render_verified_pseudocode(verified),
                        dot: projection::render_dot(verified.ir()),
                    }
                }
                ProjectionTarget::Draft => {
                    let Some(draft) = self.draft.as_ref() else {
                        return AgentResponse::ProtocolError {
                            message: "no draft function to project".into(),
                        };
                    };
                    AgentResponse::Projected {
                        pseudocode: projection::render_pseudocode(draft),
                        dot: projection::render_dot(draft),
                    }
                }
            },
            AgentRequest::ExportIr { target } => match target.unwrap_or(ProjectionTarget::Active) {
                ProjectionTarget::Active => {
                    let Some(active) = self.active.as_ref() else {
                        return AgentResponse::ProtocolError {
                            message: "no committed active function to export".into(),
                        };
                    };
                    AgentResponse::IrExported {
                        func: active.verified().raw_ir().clone(),
                    }
                }
                ProjectionTarget::Draft => {
                    let Some(draft) = self.draft.as_ref() else {
                        return AgentResponse::ProtocolError {
                            message: "no draft function to export".into(),
                        };
                    };
                    AgentResponse::IrExported {
                        func: draft.clone(),
                    }
                }
            },
            AgentRequest::BehavioralDiff {
                num_random_cases,
                seed,
            } => {
                let (Some(old_fn), Some(new_fn)) = (self.previous.as_ref(), self.active.as_ref())
                else {
                    return AgentResponse::ProtocolError {
                        message: "behavioral diff requires both a previous and an active committed revision".into(),
                    };
                };
                let bounded_cases = num_random_cases.min(MAX_DIFF_RANDOM_CASES);
                let report =
                    diff::run_behavioral_diff(old_fn, new_fn, host, bounded_cases, seed, |_, _| {
                        Ok(())
                    });
                AgentResponse::DiffCompleted { report }
            }
        }
    }

    pub fn handle_json(&mut self, json_req: &str, host: &HostBindings) -> String {
        let resp = match serde_json::from_str::<AgentRequest>(json_req) {
            Ok(req) => self.handle(req, host),
            Err(err) => AgentResponse::ProtocolError {
                message: format!("invalid JSON request: {err}"),
            },
        };
        serde_json::to_string(&resp).unwrap_or_else(|err| {
            format!(
                r#"{{"status":"protocol_error","message":"failed to serialize response: {err}"}}"#
            )
        })
    }

    pub fn active_func(&self) -> Option<&CompiledFunc> {
        self.active.as_ref()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_json(
        session: &mut AgentSession,
        req: &AgentRequest,
        host: &HostBindings,
    ) -> AgentResponse {
        let raw_req = serde_json::to_string(req).expect("request should serialize");
        let raw_resp = session.handle_json(&raw_req, host);
        serde_json::from_str(&raw_resp).expect("response should deserialize")
    }

    #[test]
    fn multi_step_json_session_commit_reject_and_diff() {
        let mut session = AgentSession::new(CapabilityManifest::default());
        let host = HostBindings::new();

        // 1. Build v1: f(x) = x + 1, commit, and execute.
        let (entry_block, x) = match send_json(
            &mut session,
            &AgentRequest::BeginFunction {
                name: "transform".into(),
                params: vec![Ty::I64],
                ret_ty: Ty::I64,
            },
            &host,
        ) {
            AgentResponse::FunctionBegun {
                entry_block,
                param_values,
            } => (entry_block, param_values[0]),
            other => panic!("expected FunctionBegun, got {other:?}"),
        };

        let one = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: entry_block,
                result_ty: Some(Ty::I64),
                op: Op::ConstI64(1),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v),
                inst_index: 0,
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let sum = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: entry_block,
                result_ty: Some(Ty::I64),
                op: Op::Add(x, one),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v),
                inst_index: 1,
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        assert!(matches!(
            send_json(
                &mut session,
                &AgentRequest::SetTerminator {
                    block: entry_block,
                    terminator: Terminator::Return(sum),
                },
                &host,
            ),
            AgentResponse::TerminatorSet { block } if block == entry_block
        ));

        match send_json(&mut session, &AgentRequest::Commit, &host) {
            AgentResponse::Committed {
                revision,
                verified_pseudocode,
                dot,
            } => {
                assert_eq!(revision, 1);
                assert_eq!(session.revision(), 1);
                assert!(session.active_func().is_some());
                assert!(!verified_pseudocode.is_empty());
                assert!(!dot.is_empty());
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        match send_json(
            &mut session,
            &AgentRequest::Execute { args: vec![41] },
            &host,
        ) {
            AgentResponse::Executed { outcome } => {
                assert_eq!(outcome.return_value, 42);
                assert_eq!(outcome.live_buffers_remaining, 0);
            }
            other => panic!("expected Executed, got {other:?}"),
        }

        // 2. Attempt invalid mutation (UseAfterMove): commit must be rejected while v1 stays active.
        let (bad_entry, bad_x) = match send_json(
            &mut session,
            &AgentRequest::BeginFunction {
                name: "transform_bad".into(),
                params: vec![Ty::I64],
                ret_ty: Ty::I64,
            },
            &host,
        ) {
            AgentResponse::FunctionBegun {
                entry_block,
                param_values,
            } => (entry_block, param_values[0]),
            other => panic!("expected FunctionBegun, got {other:?}"),
        };

        let buf = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: bad_entry,
                result_ty: Some(Ty::OwnedBuf),
                op: Op::AllocBuf(bad_x),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let _moved_once = send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: bad_entry,
                result_ty: Some(Ty::OwnedBuf),
                op: Op::Move(buf),
            },
            &host,
        );
        let _moved_twice = send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: bad_entry,
                result_ty: Some(Ty::OwnedBuf),
                op: Op::Move(buf),
            },
            &host,
        );
        let _ = send_json(
            &mut session,
            &AgentRequest::SetTerminator {
                block: bad_entry,
                terminator: Terminator::Return(bad_x),
            },
            &host,
        );

        assert!(matches!(
            send_json(&mut session, &AgentRequest::Commit, &host),
            AgentResponse::VerifyRejected {
                error: VerifyError::UseAfterMove { .. }
            }
        ));
        assert_eq!(session.revision(), 1);

        // Previous active v1 still executes cleanly after rejected commit.
        match send_json(
            &mut session,
            &AgentRequest::Execute { args: vec![9] },
            &host,
        ) {
            AgentResponse::Executed { outcome } => assert_eq!(outcome.return_value, 10),
            other => panic!("expected active v1 to keep executing, got {other:?}"),
        }

        // 3. Build v2: f(x) = x * 2 using AllocBuf + BorrowMut + BufWrite + BufRead, commit, and diff.
        let (v2_entry, v2_x) = match send_json(
            &mut session,
            &AgentRequest::BeginFunction {
                name: "transform".into(),
                params: vec![Ty::I64],
                ret_ty: Ty::I64,
            },
            &host,
        ) {
            AgentResponse::FunctionBegun {
                entry_block,
                param_values,
            } => (entry_block, param_values[0]),
            other => panic!("expected FunctionBegun, got {other:?}"),
        };

        let two = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::I64),
                op: Op::ConstI64(2),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let doubled = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::I64),
                op: Op::Mul(v2_x, two),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let zero = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::I64),
                op: Op::ConstI64(0),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let owned_buf = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::OwnedBuf),
                op: Op::AllocBuf(zero),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        let mut_ref = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::RefMutBuf),
                op: Op::BorrowMut(owned_buf),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        assert!(matches!(
            send_json(
                &mut session,
                &AgentRequest::AppendInst {
                    block: v2_entry,
                    result_ty: None,
                    op: Op::BufWrite {
                        buf: mut_ref,
                        val: doubled,
                    },
                },
                &host,
            ),
            AgentResponse::InstAppended { result: None, .. }
        ));

        let read_back = match send_json(
            &mut session,
            &AgentRequest::AppendInst {
                block: v2_entry,
                result_ty: Some(Ty::I64),
                op: Op::BufRead(mut_ref),
            },
            &host,
        ) {
            AgentResponse::InstAppended {
                result: Some(v), ..
            } => v,
            other => panic!("expected InstAppended, got {other:?}"),
        };

        assert!(matches!(
            send_json(
                &mut session,
                &AgentRequest::SetTerminator {
                    block: v2_entry,
                    terminator: Terminator::Return(read_back),
                },
                &host,
            ),
            AgentResponse::TerminatorSet { .. }
        ));

        assert!(matches!(
            send_json(&mut session, &AgentRequest::Commit, &host),
            AgentResponse::Committed { revision: 2, .. }
        ));

        match send_json(
            &mut session,
            &AgentRequest::Execute { args: vec![21] },
            &host,
        ) {
            AgentResponse::Executed { outcome } => {
                assert_eq!(outcome.return_value, 42);
                assert_eq!(outcome.buffers_allocated, 1);
                assert_eq!(outcome.buffers_dropped, 1);
                assert_eq!(outcome.live_buffers_remaining, 0);
            }
            other => panic!("expected Executed, got {other:?}"),
        }

        match send_json(
            &mut session,
            &AgentRequest::BehavioralDiff {
                num_random_cases: 16,
                seed: 12345,
            },
            &host,
        ) {
            AgentResponse::DiffCompleted { report } => {
                assert!(report.cases_tested >= 16);
                assert!(!report.divergences.is_empty());
                assert_eq!(report.leaked_buffers_detected, 0);
            }
            other => panic!("expected DiffCompleted, got {other:?}"),
        }
    }

    #[test]
    fn protocol_errors_are_returned_without_panicking() {
        let mut session = AgentSession::new(CapabilityManifest::default());
        let host = HostBindings::new();

        // Malformed JSON returns ProtocolError.
        let bad_resp: AgentResponse =
            serde_json::from_str(&session.handle_json("{not valid json", &host))
                .expect("error response should be valid JSON");
        assert!(matches!(bad_resp, AgentResponse::ProtocolError { .. }));

        // Missing draft / active / previous return ProtocolError.
        assert!(matches!(
            session.handle(AgentRequest::Commit, &host),
            AgentResponse::ProtocolError { .. }
        ));
        assert!(matches!(
            session.handle(AgentRequest::Execute { args: vec![] }, &host),
            AgentResponse::ProtocolError { .. }
        ));
        assert!(matches!(
            session.handle(AgentRequest::Project { target: None }, &host),
            AgentResponse::ProtocolError { .. }
        ));
        assert!(matches!(
            session.handle(
                AgentRequest::BehavioralDiff {
                    num_random_cases: 4,
                    seed: 1,
                },
                &host,
            ),
            AgentResponse::ProtocolError { .. }
        ));

        // Out-of-bounds block IDs return ProtocolError instead of panicking.
        let _ = session.handle(
            AgentRequest::BeginFunction {
                name: "bounds_check".into(),
                params: vec![],
                ret_ty: Ty::I64,
            },
            &host,
        );
        assert!(matches!(
            session.handle(
                AgentRequest::AppendInst {
                    block: BlockId(99),
                    result_ty: Some(Ty::I64),
                    op: Op::ConstI64(0),
                },
                &host,
            ),
            AgentResponse::ProtocolError { .. }
        ));
        assert!(matches!(
            session.handle(
                AgentRequest::SetTerminator {
                    block: BlockId(99),
                    terminator: Terminator::Return(ValueId(0)),
                },
                &host,
            ),
            AgentResponse::ProtocolError { .. }
        ));
    }
}
