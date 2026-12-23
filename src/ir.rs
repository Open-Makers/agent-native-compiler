use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ty {
    I64,
    Bool,
    OwnedBuf,
    RefBuf,
    RefMutBuf,
}

impl Ty {
    pub fn is_scalar(self) -> bool {
        matches!(self, Ty::I64 | Ty::Bool)
    }

    pub fn is_ref(self) -> bool {
        matches!(self, Ty::RefBuf | Ty::RefMutBuf)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueDef {
    pub ty: Ty,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Op {
    ConstI64(i64),
    ConstBool(bool),
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Div(ValueId, ValueId),
    Rem(ValueId, ValueId),
    BitAnd(ValueId, ValueId),
    Select {
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },
    Eq(ValueId, ValueId),
    Lt(ValueId, ValueId),
    Gt(ValueId, ValueId),
    AllocBuf(ValueId),
    Move(ValueId),
    BorrowShared(ValueId),
    BorrowMut(ValueId),
    BufRead(ValueId),
    BufWrite {
        buf: ValueId,
        val: ValueId,
    },
    CallCap {
        cap: String,
        args: Vec<ValueId>,
    },
    Drop(ValueId),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inst {
    pub result: Option<ValueId>,
    pub op: Op,
    /// Index of the originating instruction in the source `BasicBlock` (`None` for verifier-inserted `Drop`).
    pub source_inst: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValueId>,
    },
    Branch {
        cond: ValueId,
        then_target: BlockId,
        then_args: Vec<ValueId>,
        else_target: BlockId,
        else_args: Vec<ValueId>,
    },
    Return(ValueId),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasicBlock {
    pub params: Vec<(ValueId, Ty)>,
    pub insts: Vec<Inst>,
    pub terminator: Option<Terminator>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrFunc {
    pub name: String,
    pub ret_ty: Ty,
    pub values: Vec<ValueDef>,
    pub blocks: Vec<BasicBlock>,
}

impl IrFunc {
    pub fn new(
        name: impl Into<String>,
        entry_params: Vec<Ty>,
        ret_ty: Ty,
    ) -> (Self, BlockId, Vec<ValueId>) {
        let mut values = Vec::new();
        let mut params = Vec::with_capacity(entry_params.len());
        let mut param_ids = Vec::with_capacity(entry_params.len());
        for ty in entry_params {
            let id = ValueId(values.len() as u32);
            values.push(ValueDef { ty });
            params.push((id, ty));
            param_ids.push(id);
        }
        let entry = BasicBlock {
            params,
            insts: Vec::new(),
            terminator: None,
        };
        (
            Self {
                name: name.into(),
                ret_ty,
                values,
                blocks: vec![entry],
            },
            BlockId(0),
            param_ids,
        )
    }

    pub fn add_block(&mut self, param_tys: Vec<Ty>) -> (BlockId, Vec<ValueId>) {
        let mut params = Vec::with_capacity(param_tys.len());
        let mut ids = Vec::with_capacity(param_tys.len());
        for ty in param_tys {
            let id = ValueId(self.values.len() as u32);
            self.values.push(ValueDef { ty });
            params.push((id, ty));
            ids.push(id);
        }
        let bid = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            params,
            insts: Vec::new(),
            terminator: None,
        });
        (bid, ids)
    }

    pub fn append_inst(
        &mut self,
        block: BlockId,
        result_ty: Option<Ty>,
        op: Op,
    ) -> Option<ValueId> {
        let res = result_ty.map(|ty| {
            let id = ValueId(self.values.len() as u32);
            self.values.push(ValueDef { ty });
            id
        });
        let b = &mut self.blocks[block.0 as usize];
        let src_idx = b.insts.len() as u32;
        b.insts.push(Inst {
            result: res,
            op,
            source_inst: Some(src_idx),
        });
        res
    }

    pub fn set_terminator(&mut self, block: BlockId, term: Terminator) {
        self.blocks[block.0 as usize].terminator = Some(term);
    }

    pub fn val_ty(&self, v: ValueId) -> Option<Ty> {
        self.values.get(v.0 as usize).map(|d| d.ty)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapSig {
    pub params: Vec<Ty>,
    pub ret: Ty,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub capabilities: BTreeMap<String, CapSig>,
    pub max_fuel: u64,
    pub max_live_buffers: usize,
}

impl Default for CapabilityManifest {
    fn default() -> Self {
        Self {
            capabilities: BTreeMap::new(),
            max_fuel: 10_000,
            max_live_buffers: 64,
        }
    }
}
