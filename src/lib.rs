pub mod aot;
pub mod api;
pub mod arcade;
pub mod diff;
pub mod ir;
pub mod jit;
pub mod mcp;
pub mod projection;
pub mod verify;

use crate::ir::{BlockId, CapabilityManifest, IrFunc, ValueId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Verified, drop-elaborated IR graph.
///
/// Only `verify::verify` can construct this type via `VerifiedFunc::from_verified_parts`,
/// guaranteeing at the type level that `jit::compile` never lowers unverified IR.
#[derive(Debug, Clone)]
pub struct VerifiedFunc {
    raw_func: IrFunc,
    func: IrFunc,
    manifest: CapabilityManifest,
}

impl VerifiedFunc {
    pub(crate) fn from_verified_parts(
        raw_func: IrFunc,
        func: IrFunc,
        manifest: CapabilityManifest,
    ) -> Self {
        Self {
            raw_func,
            func,
            manifest,
        }
    }

    pub fn raw_ir(&self) -> &IrFunc {
        &self.raw_func
    }

    pub fn ir(&self) -> &IrFunc {
        &self.func
    }

    pub fn manifest(&self) -> &CapabilityManifest {
        &self.manifest
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifyError {
    EmptyBlocks,
    MissingTerminator {
        block: BlockId,
    },
    InvalidEntrySignature,
    InvalidReturnType {
        expected: crate::ir::Ty,
        got: crate::ir::Ty,
        block: BlockId,
    },
    JumpToEntryBlock {
        from: BlockId,
    },
    InvalidBlockTarget {
        from: BlockId,
        target: BlockId,
    },
    UnreachableBlock {
        block: BlockId,
    },
    InvalidValueId {
        block: BlockId,
        inst: Option<u32>,
        value: ValueId,
    },
    DuplicateOrMissingValueDef {
        value: ValueId,
    },
    ManualDropForbidden {
        block: BlockId,
        inst: u32,
    },
    TypeMismatch {
        block: BlockId,
        inst: Option<u32>,
        detail: String,
    },
    ValueDoesNotDominateUse {
        block: BlockId,
        inst: Option<u32>,
        value: ValueId,
    },
    CrossBlockRefForbidden {
        block: BlockId,
        inst: Option<u32>,
        value: ValueId,
    },
    ImplicitCrossBlockOwnedUse {
        block: BlockId,
        inst: Option<u32>,
        value: ValueId,
    },
    UseAfterMove {
        block: BlockId,
        inst: Option<u32>,
        value: ValueId,
    },
    MoveWhileBorrowed {
        block: BlockId,
        inst: Option<u32>,
        owner: ValueId,
    },
    ConflictingBorrow {
        block: BlockId,
        inst: Option<u32>,
        owner: ValueId,
    },
    AsymmetricBranchMove {
        block: BlockId,
        value: ValueId,
    },
    UndeclaredCapability {
        block: BlockId,
        inst: u32,
        cap: String,
    },
    InvalidCapabilitySignature {
        cap: String,
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeError {
    CompileError(String),
    ArgumentCountMismatch { expected: usize, got: usize },
    OutOfFuel,
    BufferLimitExceeded { max: usize },
    InvalidBufferHandle { handle: i64 },
    DoubleFree { handle: i64 },
    UndeclaredCapabilityCall { cap: String },
    MissingHostCapabilityHandler { cap: String },
    CapabilityFailed { cap: String, message: String },
    HostPanic,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOutcome {
    pub return_value: i64,
    pub fuel_consumed: u64,
    pub buffers_allocated: u64,
    pub buffers_dropped: u64,
    pub live_buffers_remaining: usize,
    pub capability_calls: BTreeMap<String, u64>,
}
