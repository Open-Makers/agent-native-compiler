use crate::ir::{CapSig, IrFunc, Op, Terminator, Ty, ValueId};
use crate::{ExecOutcome, RuntimeError, VerifiedFunc};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value,
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

pub type HostCapFn =
    Arc<dyn Fn(&mut CapCallContext<'_>, &[CapArg]) -> Result<i64, String> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapArg {
    I64(i64),
    Bool(bool),
    RefBuf(usize),
    RefMutBuf(usize),
}

pub struct CapCallContext<'a> {
    buffers: &'a mut [Option<i64>],
    readable: BTreeSet<usize>,
    writable: BTreeSet<usize>,
}

impl<'a> CapCallContext<'a> {
    fn new(
        buffers: &'a mut [Option<i64>],
        readable: BTreeSet<usize>,
        writable: BTreeSet<usize>,
    ) -> Self {
        Self {
            buffers,
            readable,
            writable,
        }
    }

    pub fn read_buf(&self, idx: usize) -> Result<i64, String> {
        if !self.readable.contains(&idx) {
            return Err(format!(
                "buffer index {idx} was not borrowed for this capability call"
            ));
        }
        self.buffers
            .get(idx)
            .and_then(|slot| *slot)
            .ok_or_else(|| format!("invalid buffer index {idx}"))
    }

    pub fn write_buf(&mut self, idx: usize, val: i64) -> Result<(), String> {
        if !self.writable.contains(&idx) {
            return Err(format!(
                "buffer index {idx} was not mutably borrowed (&mut Buf) for this capability call"
            ));
        }
        match self.buffers.get_mut(idx) {
            Some(slot @ Some(_)) => {
                *slot = Some(val);
                Ok(())
            }
            _ => Err(format!("invalid buffer index {idx}")),
        }
    }
}

pub type StateSnapshotHook = Arc<dyn Fn() -> Box<dyn Fn() + Send + Sync> + Send + Sync>;

#[derive(Default, Clone)]
pub struct HostBindings {
    pub handlers: BTreeMap<String, HostCapFn>,
    on_call_start: Option<Arc<dyn Fn() + Send + Sync>>,
    snapshot_hook: Option<StateSnapshotHook>,
}

impl HostBindings {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<F>(&mut self, name: impl Into<String>, f: F)
    where
        F: Fn(&mut CapCallContext<'_>, &[CapArg]) -> Result<i64, String> + Send + Sync + 'static,
    {
        self.handlers.insert(name.into(), Arc::new(f));
    }

    pub fn set_on_call_start<F>(&mut self, f: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        self.on_call_start = Some(Arc::new(f));
    }

    pub fn notify_call_start(&self) {
        if let Some(hook) = &self.on_call_start {
            hook();
        }
    }

    pub fn set_snapshot_hook<F>(&mut self, f: F)
    where
        F: Fn() -> Box<dyn Fn() + Send + Sync> + Send + Sync + 'static,
    {
        self.snapshot_hook = Some(Arc::new(f));
    }

    pub fn snapshot(&self) -> Option<Box<dyn Fn() + Send + Sync>> {
        self.snapshot_hook.as_ref().map(|hook| hook())
    }
}

#[repr(C)]
struct RuntimeCtx<'a> {
    fuel: u64,
    trap_flag: u64,
    max_live_buffers: usize,
    live_buffers: usize,
    buffers_allocated: u64,
    buffers_dropped: u64,
    buffers: Vec<Option<i64>>,
    trap: Option<RuntimeError>,
    cap_table: &'a [(String, CapSig)],
    host: &'a HostBindings,
    capability_calls: BTreeMap<String, u64>,
}

const _: () = {
    assert!(std::mem::offset_of!(RuntimeCtx<'static>, fuel) == 0);
    assert!(std::mem::offset_of!(RuntimeCtx<'static>, trap_flag) == 8);
};

type JitEntryFn = unsafe extern "C" fn(*mut c_void, *const i64) -> i64;

fn with_ctx<R>(ctx_raw: *mut c_void, default: R, f: impl FnOnce(&mut RuntimeCtx<'_>) -> R) -> R {
    if ctx_raw.is_null() {
        return default;
    }
    let ctx_ptr = ctx_raw.cast::<RuntimeCtx<'_>>();
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `ctx_ptr` points to the live `RuntimeCtx` owned by `CompiledFunc::call`
        // on the current thread, and helper calls are strictly sequential.
        let ctx = unsafe { &mut *ctx_ptr };
        f(ctx)
    }));
    match res {
        Ok(val) => val,
        Err(_) => {
            // SAFETY: `ctx_ptr` remains valid after unwinding is caught.
            let ctx = unsafe { &mut *ctx_ptr };
            ctx.trap = Some(RuntimeError::HostPanic);
            ctx.trap_flag = 1;
            default
        }
    }
}

extern "C" fn __anc_out_of_fuel(ctx: *mut c_void) {
    with_ctx(ctx, (), |ctx| {
        ctx.trap = Some(RuntimeError::OutOfFuel);
        ctx.trap_flag = 1;
    });
}

extern "C" fn __anc_alloc_buf(ctx: *mut c_void, init_val: i64) -> i64 {
    with_ctx(ctx, -1, |ctx| {
        if ctx.live_buffers >= ctx.max_live_buffers {
            ctx.trap = Some(RuntimeError::BufferLimitExceeded {
                max: ctx.max_live_buffers,
            });
            ctx.trap_flag = 1;
            return -1;
        }
        ctx.buffers.push(Some(init_val));
        ctx.live_buffers += 1;
        ctx.buffers_allocated += 1;
        (ctx.buffers.len() - 1) as i64
    })
}

extern "C" fn __anc_buf_read(ctx: *mut c_void, handle: i64) -> i64 {
    with_ctx(ctx, 0, |ctx| {
        let val = usize::try_from(handle)
            .ok()
            .and_then(|idx| ctx.buffers.get(idx))
            .and_then(|slot| *slot);
        match val {
            Some(v) => v,
            None => {
                ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle });
                ctx.trap_flag = 1;
                0
            }
        }
    })
}

extern "C" fn __anc_buf_write(ctx: *mut c_void, handle: i64, val: i64) {
    with_ctx(ctx, (), |ctx| {
        let slot = usize::try_from(handle)
            .ok()
            .and_then(|idx| ctx.buffers.get_mut(idx));
        match slot {
            Some(entry @ Some(_)) => {
                *entry = Some(val);
            }
            _ => {
                ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle });
                ctx.trap_flag = 1;
            }
        }
    });
}

extern "C" fn __anc_drop_buf(ctx: *mut c_void, handle: i64) {
    with_ctx(ctx, (), |ctx| {
        let Ok(idx) = usize::try_from(handle) else {
            ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle });
            ctx.trap_flag = 1;
            return;
        };
        if idx >= ctx.buffers.len() {
            ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle });
            ctx.trap_flag = 1;
            return;
        }
        match &mut ctx.buffers[idx] {
            slot @ Some(_) => {
                *slot = None;
                ctx.live_buffers -= 1;
                ctx.buffers_dropped += 1;
            }
            None => {
                ctx.trap = Some(RuntimeError::DoubleFree { handle });
                ctx.trap_flag = 1;
            }
        }
    });
}

extern "C" fn __anc_call_cap(
    ctx: *mut c_void,
    cap_idx: i64,
    args_ptr: *const i64,
    argc: i64,
) -> i64 {
    with_ctx(ctx, 0, |ctx| {
        let cap_table = ctx.cap_table;
        let host = ctx.host;
        let Some((cap_name, cap_sig)) = usize::try_from(cap_idx)
            .ok()
            .and_then(|idx| cap_table.get(idx))
        else {
            ctx.trap = Some(RuntimeError::UndeclaredCapabilityCall {
                cap: format!("#{cap_idx}"),
            });
            ctx.trap_flag = 1;
            return 0;
        };

        let Some(handler) = host.handlers.get(cap_name) else {
            ctx.trap = Some(RuntimeError::MissingHostCapabilityHandler {
                cap: cap_name.clone(),
            });
            ctx.trap_flag = 1;
            return 0;
        };

        let raw_args: &[i64] = if argc == 0 {
            &[]
        } else {
            let Ok(count) = usize::try_from(argc) else {
                ctx.trap = Some(RuntimeError::CompileError(
                    "negative capability argument count".into(),
                ));
                ctx.trap_flag = 1;
                return 0;
            };
            if args_ptr.is_null() {
                ctx.trap = Some(RuntimeError::CompileError(
                    "null capability argument pointer".into(),
                ));
                ctx.trap_flag = 1;
                return 0;
            }
            // SAFETY: JIT code allocates an 8-byte-aligned stack slot of `count` `i64`s
            // and passes its address to `__anc_call_cap`.
            unsafe { std::slice::from_raw_parts(args_ptr, count) }
        };

        if raw_args.len() != cap_sig.params.len() {
            ctx.trap = Some(RuntimeError::ArgumentCountMismatch {
                expected: cap_sig.params.len(),
                got: raw_args.len(),
            });
            ctx.trap_flag = 1;
            return 0;
        }

        let mut cap_args = Vec::with_capacity(raw_args.len());
        let mut readable = BTreeSet::new();
        let mut writable = BTreeSet::new();
        for (raw, ty) in raw_args.iter().copied().zip(cap_sig.params.iter().copied()) {
            match ty {
                Ty::I64 => cap_args.push(CapArg::I64(raw)),
                Ty::Bool => cap_args.push(CapArg::Bool(raw != 0)),
                Ty::RefBuf => {
                    let valid = usize::try_from(raw)
                        .ok()
                        .and_then(|idx| ctx.buffers.get(idx))
                        .and_then(|slot| *slot)
                        .is_some();
                    if !valid {
                        ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle: raw });
                        ctx.trap_flag = 1;
                        return 0;
                    }
                    let idx = raw as usize;
                    readable.insert(idx);
                    cap_args.push(CapArg::RefBuf(idx));
                }
                Ty::RefMutBuf => {
                    let valid = usize::try_from(raw)
                        .ok()
                        .and_then(|idx| ctx.buffers.get(idx))
                        .and_then(|slot| *slot)
                        .is_some();
                    if !valid {
                        ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle: raw });
                        ctx.trap_flag = 1;
                        return 0;
                    }
                    let idx = raw as usize;
                    readable.insert(idx);
                    writable.insert(idx);
                    cap_args.push(CapArg::RefMutBuf(idx));
                }
                Ty::OwnedBuf => {
                    ctx.trap = Some(RuntimeError::InvalidBufferHandle { handle: raw });
                    ctx.trap_flag = 1;
                    return 0;
                }
            }
        }

        *ctx.capability_calls.entry(cap_name.clone()).or_insert(0) += 1;

        let mut cap_ctx = CapCallContext::new(&mut ctx.buffers, readable, writable);
        match handler(&mut cap_ctx, &cap_args) {
            Ok(ret) => {
                if cap_sig.ret == Ty::Bool {
                    i64::from(ret != 0)
                } else {
                    ret
                }
            }
            Err(message) => {
                ctx.trap = Some(RuntimeError::CapabilityFailed {
                    cap: cap_name.clone(),
                    message,
                });
                ctx.trap_flag = 1;
                0
            }
        }
    })
}

pub struct CompiledFunc {
    module: Option<JITModule>,
    code_ptr: *const u8,
    verified: VerifiedFunc,
    cap_table: Vec<(String, CapSig)>,
}

impl Drop for CompiledFunc {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: `CompiledFunc` exclusively owns `module` and no JIT code is executing.
            unsafe {
                module.free_memory();
            }
        }
    }
}

fn declare_import(
    module: &mut JITModule,
    name: &str,
    params: &[types::Type],
    returns: &[types::Type],
) -> Result<FuncId, RuntimeError> {
    let mut sig = module.make_signature();
    for &ty in params {
        sig.params.push(AbiParam::new(ty));
    }
    for &ty in returns {
        sig.returns.push(AbiParam::new(ty));
    }
    module
        .declare_function(name, Linkage::Import, &sig)
        .map_err(|e| RuntimeError::CompileError(format!("failed to declare helper {name}: {e}")))
}

fn compute_rpo(ir: &IrFunc) -> Result<Vec<usize>, RuntimeError> {
    if ir.blocks.is_empty() {
        return Err(RuntimeError::CompileError(
            "IR function has no basic blocks".into(),
        ));
    }
    let n = ir.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);

    let mut stack: Vec<(usize, u8)> = vec![(0, 0)];
    visited[0] = true;

    while let Some((bid, stage)) = stack.pop() {
        let term = ir.blocks[bid].terminator.as_ref().ok_or_else(|| {
            RuntimeError::CompileError(format!("block bb{bid} is missing a terminator"))
        })?;
        match term {
            Terminator::Return(_) => {
                postorder.push(bid);
            }
            Terminator::Jump { target, .. } => {
                let t = target.0 as usize;
                if t >= n {
                    return Err(RuntimeError::CompileError(format!(
                        "invalid jump target bb{t} from bb{bid}"
                    )));
                }
                if stage == 0 {
                    stack.push((bid, 1));
                    if !visited[t] {
                        visited[t] = true;
                        stack.push((t, 0));
                    }
                } else {
                    postorder.push(bid);
                }
            }
            Terminator::Branch {
                then_target,
                else_target,
                ..
            } => {
                let t = then_target.0 as usize;
                let e = else_target.0 as usize;
                if t >= n || e >= n {
                    return Err(RuntimeError::CompileError(format!(
                        "invalid branch target from bb{bid}"
                    )));
                }
                match stage {
                    0 => {
                        stack.push((bid, 1));
                        if !visited[e] {
                            visited[e] = true;
                            stack.push((e, 0));
                        }
                    }
                    1 => {
                        stack.push((bid, 2));
                        if !visited[t] {
                            visited[t] = true;
                            stack.push((t, 0));
                        }
                    }
                    _ => {
                        postorder.push(bid);
                    }
                }
            }
        }
    }

    postorder.reverse();
    Ok(postorder)
}

fn set_val(val_map: &mut [Option<Value>], id: ValueId, val: Value) -> Result<(), RuntimeError> {
    let slot = val_map
        .get_mut(id.0 as usize)
        .ok_or_else(|| RuntimeError::CompileError(format!("value id v{} out of bounds", id.0)))?;
    *slot = Some(val);
    Ok(())
}

fn get_val(val_map: &[Option<Value>], id: ValueId) -> Result<Value, RuntimeError> {
    val_map
        .get(id.0 as usize)
        .copied()
        .flatten()
        .ok_or_else(|| {
            RuntimeError::CompileError(format!("value v{} used before definition", id.0))
        })
}

fn emit_trap_check(bx: &mut FunctionBuilder<'_>, ctx_ptr: Value, trap_exit_block: Block) {
    let trap = bx
        .ins()
        .load(types::I64, MemFlagsData::trusted(), ctx_ptr, 8);
    let cont_block = bx.create_block();
    bx.ins().brif(trap, trap_exit_block, &[], cont_block, &[]);
    bx.switch_to_block(cont_block);
}

impl CompiledFunc {
    pub fn compile(verified: &VerifiedFunc) -> Result<Self, RuntimeError> {
        let ir = verified.ir();
        let rpo = compute_rpo(ir)?;

        let cap_table: Vec<(String, CapSig)> = verified
            .manifest()
            .capabilities
            .iter()
            .map(|(name, sig)| (name.clone(), sig.clone()))
            .collect();
        let cap_indices: HashMap<&str, usize> = cap_table
            .iter()
            .enumerate()
            .map(|(idx, (name, _))| (name.as_str(), idx))
            .collect();

        let mut builder = JITBuilder::new(cranelift_module::default_libcall_names())
            .map_err(|e| RuntimeError::CompileError(format!("failed to create JITBuilder: {e}")))?;
        builder.symbol("__anc_out_of_fuel", __anc_out_of_fuel as *const u8);
        builder.symbol("__anc_alloc_buf", __anc_alloc_buf as *const u8);
        builder.symbol("__anc_buf_read", __anc_buf_read as *const u8);
        builder.symbol("__anc_buf_write", __anc_buf_write as *const u8);
        builder.symbol("__anc_drop_buf", __anc_drop_buf as *const u8);
        builder.symbol("__anc_call_cap", __anc_call_cap as *const u8);

        let mut module = JITModule::new(builder);
        let target_config = module.target_config();
        let ptr_ty = target_config.pointer_type();

        let out_of_fuel_id = declare_import(&mut module, "__anc_out_of_fuel", &[ptr_ty], &[])?;
        let alloc_buf_id = declare_import(
            &mut module,
            "__anc_alloc_buf",
            &[ptr_ty, types::I64],
            &[types::I64],
        )?;
        let buf_read_id = declare_import(
            &mut module,
            "__anc_buf_read",
            &[ptr_ty, types::I64],
            &[types::I64],
        )?;
        let buf_write_id = declare_import(
            &mut module,
            "__anc_buf_write",
            &[ptr_ty, types::I64, types::I64],
            &[],
        )?;
        let drop_buf_id =
            declare_import(&mut module, "__anc_drop_buf", &[ptr_ty, types::I64], &[])?;
        let call_cap_id = declare_import(
            &mut module,
            "__anc_call_cap",
            &[ptr_ty, types::I64, ptr_ty, types::I64],
            &[types::I64],
        )?;

        let mut entry_sig = module.make_signature();
        entry_sig.params.push(AbiParam::new(ptr_ty));
        entry_sig.params.push(AbiParam::new(ptr_ty));
        entry_sig.returns.push(AbiParam::new(types::I64));

        let func_id = module
            .declare_function("__anc_entry", Linkage::Export, &entry_sig)
            .map_err(|e| {
                RuntimeError::CompileError(format!("failed to declare JIT entrypoint: {e}"))
            })?;

        let mut ctx = module.make_context();
        ctx.func.signature = entry_sig;

        let out_of_fuel_ref = module.declare_func_in_func(out_of_fuel_id, &mut ctx.func);
        let alloc_buf_ref = module.declare_func_in_func(alloc_buf_id, &mut ctx.func);
        let buf_read_ref = module.declare_func_in_func(buf_read_id, &mut ctx.func);
        let buf_write_ref = module.declare_func_in_func(buf_write_id, &mut ctx.func);
        let drop_buf_ref = module.declare_func_in_func(drop_buf_id, &mut ctx.func);
        let call_cap_ref = module.declare_func_in_func(call_cap_id, &mut ctx.func);

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut bx = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);

            let entry_trampoline = bx.create_block();
            let mut cl_blocks: Vec<Option<Block>> = vec![None; ir.blocks.len()];
            for &bid in &rpo {
                let cl_bb = bx.create_block();
                for _ in &ir.blocks[bid].params {
                    bx.append_block_param(cl_bb, types::I64);
                }
                cl_blocks[bid] = Some(cl_bb);
            }
            let out_of_fuel_block = bx.create_block();
            let trap_exit_block = bx.create_block();

            // Emit entry trampoline: unpack args from `*const i64` and jump into `bb0`.
            bx.append_block_params_for_function_params(entry_trampoline);
            bx.switch_to_block(entry_trampoline);
            let ctx_ptr = bx.block_params(entry_trampoline)[0];
            let args_ptr = bx.block_params(entry_trampoline)[1];

            let entry_param_count = ir.blocks[0].params.len();
            let mut entry_args = Vec::with_capacity(entry_param_count);
            for k in 0..entry_param_count {
                let offset = i32::try_from(k * 8).map_err(|_| {
                    RuntimeError::CompileError("entry parameter offset overflow".into())
                })?;
                let arg_val = bx
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), args_ptr, offset);
                entry_args.push(BlockArg::Value(arg_val));
            }
            let entry_cl_block = cl_blocks[0]
                .ok_or_else(|| RuntimeError::CompileError("missing entry block".into()))?;
            bx.ins().jump(entry_cl_block, &entry_args);

            let mut val_map: Vec<Option<Value>> = vec![None; ir.values.len()];

            // Lower blocks in RPO so every dominating definition is lowered before its uses.
            for &bid in &rpo {
                let bb = &ir.blocks[bid];
                let cl_bb = cl_blocks[bid].ok_or_else(|| {
                    RuntimeError::CompileError(format!("missing Cranelift block for bb{bid}"))
                })?;
                bx.switch_to_block(cl_bb);

                let cl_params: Vec<Value> = bx.block_params(cl_bb).to_vec();
                for ((val_id, _ty), cl_val) in bb.params.iter().zip(cl_params) {
                    set_val(&mut val_map, *val_id, cl_val)?;
                }

                // Fuel check at basic block entry.
                let fuel = bx
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ctx_ptr, 0);
                let exhausted = bx.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
                let body_block = bx.create_block();
                bx.ins()
                    .brif(exhausted, out_of_fuel_block, &[], body_block, &[]);
                bx.switch_to_block(body_block);
                let next_fuel = bx.ins().iadd_imm_s(fuel, -1);
                bx.ins()
                    .store(MemFlagsData::trusted(), next_fuel, ctx_ptr, 0);

                for inst in &bb.insts {
                    let produced: Option<Value> = match &inst.op {
                        Op::ConstI64(c) => Some(bx.ins().iconst(types::I64, *c)),
                        Op::ConstBool(b) => Some(bx.ins().iconst(types::I64, i64::from(*b))),
                        Op::Add(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            Some(bx.ins().iadd(va, vb))
                        }
                        Op::Sub(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            Some(bx.ins().isub(va, vb))
                        }
                        Op::Mul(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            Some(bx.ins().imul(va, vb))
                        }
                        Op::Div(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            let zero = bx.ins().iconst(types::I64, 0);
                            let one = bx.ins().iconst(types::I64, 1);
                            let min_val = bx.ins().iconst(types::I64, i64::MIN);
                            let neg_one = bx.ins().iconst(types::I64, -1);
                            let b_is_zero = bx.ins().icmp(IntCC::Equal, vb, zero);
                            let a_is_min = bx.ins().icmp(IntCC::Equal, va, min_val);
                            let b_is_neg1 = bx.ins().icmp(IntCC::Equal, vb, neg_one);
                            let is_overflow = bx.ins().band(a_is_min, b_is_neg1);
                            let use_one = bx.ins().bor(b_is_zero, is_overflow);
                            let safe_div = bx.ins().select(use_one, one, vb);
                            let quot = bx.ins().sdiv(va, safe_div);
                            Some(bx.ins().select(b_is_zero, zero, quot))
                        }
                        Op::Rem(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            let zero = bx.ins().iconst(types::I64, 0);
                            let one = bx.ins().iconst(types::I64, 1);
                            let min_val = bx.ins().iconst(types::I64, i64::MIN);
                            let neg_one = bx.ins().iconst(types::I64, -1);
                            let b_is_zero = bx.ins().icmp(IntCC::Equal, vb, zero);
                            let a_is_min = bx.ins().icmp(IntCC::Equal, va, min_val);
                            let b_is_neg1 = bx.ins().icmp(IntCC::Equal, vb, neg_one);
                            let is_overflow = bx.ins().band(a_is_min, b_is_neg1);
                            let use_one = bx.ins().bor(b_is_zero, is_overflow);
                            let safe_div = bx.ins().select(use_one, one, vb);
                            let rem = bx.ins().srem(va, safe_div);
                            Some(bx.ins().select(b_is_zero, zero, rem))
                        }
                        Op::BitAnd(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            Some(bx.ins().band(va, vb))
                        }
                        Op::Select {
                            cond,
                            then_val,
                            else_val,
                        } => {
                            let vcond = get_val(&val_map, *cond)?;
                            let vthen = get_val(&val_map, *then_val)?;
                            let velse = get_val(&val_map, *else_val)?;
                            Some(bx.ins().select(vcond, vthen, velse))
                        }
                        Op::Eq(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            let cmp = bx.ins().icmp(IntCC::Equal, va, vb);
                            Some(bx.ins().uextend(types::I64, cmp))
                        }
                        Op::Lt(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            let cmp = bx.ins().icmp(IntCC::SignedLessThan, va, vb);
                            Some(bx.ins().uextend(types::I64, cmp))
                        }
                        Op::Gt(a, b) => {
                            let va = get_val(&val_map, *a)?;
                            let vb = get_val(&val_map, *b)?;
                            let cmp = bx.ins().icmp(IntCC::SignedGreaterThan, va, vb);
                            Some(bx.ins().uextend(types::I64, cmp))
                        }
                        Op::Move(a) | Op::BorrowShared(a) | Op::BorrowMut(a) => {
                            Some(get_val(&val_map, *a)?)
                        }
                        Op::AllocBuf(a) => {
                            let va = get_val(&val_map, *a)?;
                            let call = bx.ins().call(alloc_buf_ref, &[ctx_ptr, va]);
                            let handle = bx.inst_results(call)[0];
                            emit_trap_check(&mut bx, ctx_ptr, trap_exit_block);
                            Some(handle)
                        }
                        Op::BufRead(a) => {
                            let va = get_val(&val_map, *a)?;
                            let call = bx.ins().call(buf_read_ref, &[ctx_ptr, va]);
                            let val = bx.inst_results(call)[0];
                            emit_trap_check(&mut bx, ctx_ptr, trap_exit_block);
                            Some(val)
                        }
                        Op::BufWrite { buf, val } => {
                            let vbuf = get_val(&val_map, *buf)?;
                            let vval = get_val(&val_map, *val)?;
                            bx.ins().call(buf_write_ref, &[ctx_ptr, vbuf, vval]);
                            emit_trap_check(&mut bx, ctx_ptr, trap_exit_block);
                            None
                        }
                        Op::Drop(a) => {
                            let va = get_val(&val_map, *a)?;
                            bx.ins().call(drop_buf_ref, &[ctx_ptr, va]);
                            emit_trap_check(&mut bx, ctx_ptr, trap_exit_block);
                            None
                        }
                        Op::CallCap { cap, args } => {
                            let Some(&cap_idx) = cap_indices.get(cap.as_str()) else {
                                return Err(RuntimeError::UndeclaredCapabilityCall {
                                    cap: cap.clone(),
                                });
                            };
                            let cap_idx_val = bx.ins().iconst(types::I64, cap_idx as i64);
                            let (cap_args_ptr, argc_val) = if args.is_empty() {
                                (bx.ins().iconst(ptr_ty, 0), bx.ins().iconst(types::I64, 0))
                            } else {
                                let byte_len = args
                                    .len()
                                    .checked_mul(8)
                                    .and_then(|n| u32::try_from(n).ok())
                                    .ok_or_else(|| {
                                        RuntimeError::CompileError(
                                            "capability argument buffer size overflow".into(),
                                        )
                                    })?;
                                let slot = bx.create_sized_stack_slot(StackSlotData::new(
                                    StackSlotKind::ExplicitSlot,
                                    byte_len,
                                    3,
                                ));
                                for (i, arg_id) in args.iter().enumerate() {
                                    let v = get_val(&val_map, *arg_id)?;
                                    let offset = i32::try_from(i * 8).map_err(|_| {
                                        RuntimeError::CompileError(
                                            "capability stack slot offset overflow".into(),
                                        )
                                    })?;
                                    bx.ins().stack_store(ptr_ty, v, slot, offset);
                                }
                                (
                                    bx.ins().stack_addr(ptr_ty, slot, 0),
                                    bx.ins().iconst(types::I64, args.len() as i64),
                                )
                            };
                            let call = bx.ins().call(
                                call_cap_ref,
                                &[ctx_ptr, cap_idx_val, cap_args_ptr, argc_val],
                            );
                            let ret = bx.inst_results(call)[0];
                            emit_trap_check(&mut bx, ctx_ptr, trap_exit_block);
                            Some(ret)
                        }
                    };

                    if let (Some(res_id), Some(cl_val)) = (inst.result, produced) {
                        set_val(&mut val_map, res_id, cl_val)?;
                    }
                }

                let term = bb.terminator.as_ref().ok_or_else(|| {
                    RuntimeError::CompileError(format!("block bb{bid} is missing a terminator"))
                })?;
                match term {
                    Terminator::Return(v) => {
                        let rv = get_val(&val_map, *v)?;
                        bx.ins().return_(&[rv]);
                    }
                    Terminator::Jump { target, args } => {
                        let target_bb = cl_blocks[target.0 as usize].ok_or_else(|| {
                            RuntimeError::CompileError(format!(
                                "missing target block bb{}",
                                target.0
                            ))
                        })?;
                        let mut bargs = Vec::with_capacity(args.len());
                        for a in args {
                            bargs.push(BlockArg::Value(get_val(&val_map, *a)?));
                        }
                        bx.ins().jump(target_bb, &bargs);
                    }
                    Terminator::Branch {
                        cond,
                        then_target,
                        then_args,
                        else_target,
                        else_args,
                    } => {
                        let cond_val = get_val(&val_map, *cond)?;
                        let then_bb = cl_blocks[then_target.0 as usize].ok_or_else(|| {
                            RuntimeError::CompileError(format!(
                                "missing then target block bb{}",
                                then_target.0
                            ))
                        })?;
                        let else_bb = cl_blocks[else_target.0 as usize].ok_or_else(|| {
                            RuntimeError::CompileError(format!(
                                "missing else target block bb{}",
                                else_target.0
                            ))
                        })?;
                        let mut then_bargs = Vec::with_capacity(then_args.len());
                        for a in then_args {
                            then_bargs.push(BlockArg::Value(get_val(&val_map, *a)?));
                        }
                        let mut else_bargs = Vec::with_capacity(else_args.len());
                        for a in else_args {
                            else_bargs.push(BlockArg::Value(get_val(&val_map, *a)?));
                        }
                        bx.ins()
                            .brif(cond_val, then_bb, &then_bargs, else_bb, &else_bargs);
                    }
                }
            }

            // Emit out-of-fuel exit block.
            bx.switch_to_block(out_of_fuel_block);
            bx.ins().call(out_of_fuel_ref, &[ctx_ptr]);
            let zero = bx.ins().iconst(types::I64, 0);
            bx.ins().return_(&[zero]);

            // Emit generic trap exit block.
            bx.switch_to_block(trap_exit_block);
            let zero = bx.ins().iconst(types::I64, 0);
            bx.ins().return_(&[zero]);

            bx.seal_all_blocks();
            bx.finalize(target_config);
        }

        module.define_function(func_id, &mut ctx).map_err(|e| {
            RuntimeError::CompileError(format!("failed to define JIT function: {e}"))
        })?;
        module.clear_context(&mut ctx);
        module.finalize_definitions().map_err(|e| {
            RuntimeError::CompileError(format!("failed to finalize JIT definitions: {e}"))
        })?;

        let code_ptr = module.get_finalized_function(func_id);

        Ok(Self {
            module: Some(module),
            code_ptr,
            verified: verified.clone(),
            cap_table,
        })
    }

    pub fn call(&self, args: &[i64], host: &HostBindings) -> Result<ExecOutcome, RuntimeError> {
        let ir = self.verified.ir();
        let entry_params = &ir.blocks[0].params;
        if args.len() != entry_params.len() {
            return Err(RuntimeError::ArgumentCountMismatch {
                expected: entry_params.len(),
                got: args.len(),
            });
        }

        host.notify_call_start();

        let norm_args: Vec<i64> = args
            .iter()
            .zip(entry_params.iter())
            .map(|(&raw, &(_, ty))| {
                if ty == Ty::Bool {
                    i64::from(raw != 0)
                } else {
                    raw
                }
            })
            .collect();

        let manifest = self.verified.manifest();
        let initial_fuel = manifest.max_fuel;
        let mut ctx = RuntimeCtx {
            fuel: initial_fuel,
            trap_flag: 0,
            max_live_buffers: manifest.max_live_buffers,
            live_buffers: 0,
            buffers_allocated: 0,
            buffers_dropped: 0,
            buffers: Vec::new(),
            trap: None,
            cap_table: &self.cap_table,
            host,
            capability_calls: BTreeMap::new(),
        };

        // SAFETY: `self.code_ptr` was finalized by `JITModule` with signature `JitEntryFn`,
        // and `self.module` stays alive for the lifetime of `&self`.
        let entry: JitEntryFn = unsafe { std::mem::transmute(self.code_ptr) };
        let return_value = unsafe {
            entry(
                (&mut ctx as *mut RuntimeCtx<'_>).cast::<c_void>(),
                norm_args.as_ptr(),
            )
        };

        if let Some(err) = ctx.trap {
            return Err(err);
        }

        Ok(ExecOutcome {
            return_value,
            fuel_consumed: initial_fuel.saturating_sub(ctx.fuel),
            buffers_allocated: ctx.buffers_allocated,
            buffers_dropped: ctx.buffers_dropped,
            live_buffers_remaining: ctx.live_buffers,
            capability_calls: ctx.capability_calls,
        })
    }

    pub fn verified(&self) -> &VerifiedFunc {
        &self.verified
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CapabilityManifest;

    fn build_sum_loop_func() -> IrFunc {
        // sum(n): acc = 0; i = 0; while i < n { acc += i; i += 1; } return acc;
        let (mut f, bb0, params) = IrFunc::new("sum_loop", vec![Ty::I64], Ty::I64);
        let n = params[0];
        let zero = f.append_inst(bb0, Some(Ty::I64), Op::ConstI64(0)).unwrap();
        let (bb_loop, loop_params) = f.add_block(vec![Ty::I64, Ty::I64]);
        let (bb_body, _) = f.add_block(vec![]);
        let (bb_exit, _) = f.add_block(vec![]);

        f.set_terminator(
            bb0,
            Terminator::Jump {
                target: bb_loop,
                args: vec![zero, zero],
            },
        );

        let i = loop_params[0];
        let acc = loop_params[1];
        let cond = f
            .append_inst(bb_loop, Some(Ty::Bool), Op::Lt(i, n))
            .unwrap();
        f.set_terminator(
            bb_loop,
            Terminator::Branch {
                cond,
                then_target: bb_body,
                then_args: vec![],
                else_target: bb_exit,
                else_args: vec![],
            },
        );

        let one = f
            .append_inst(bb_body, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let next_acc = f
            .append_inst(bb_body, Some(Ty::I64), Op::Add(acc, i))
            .unwrap();
        let next_i = f
            .append_inst(bb_body, Some(Ty::I64), Op::Add(i, one))
            .unwrap();
        f.set_terminator(
            bb_body,
            Terminator::Jump {
                target: bb_loop,
                args: vec![next_i, next_acc],
            },
        );

        f.set_terminator(bb_exit, Terminator::Return(acc));
        f
    }

    #[test]
    fn arithmetic_loop_and_fuel_termination() {
        let f = build_sum_loop_func();
        let manifest = CapabilityManifest {
            max_fuel: 100,
            ..Default::default()
        };
        let verified = VerifiedFunc::from_verified_parts(f.clone(), f.clone(), manifest);
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");
        let host = HostBindings::new();

        let outcome = compiled.call(&[10], &host).expect("execution failed");
        assert_eq!(outcome.return_value, 45);
        // bb0 (1) + 10*(bb_loop + bb_body) (20) + final bb_loop (1) + bb_exit (1) = 23
        assert_eq!(outcome.fuel_consumed, 23);

        // Exhaust fuel with a smaller budget.
        let tight_manifest = CapabilityManifest {
            max_fuel: 10,
            ..Default::default()
        };
        let tight_verified = VerifiedFunc::from_verified_parts(f.clone(), f, tight_manifest);
        let tight_compiled = CompiledFunc::compile(&tight_verified).expect("compile failed");
        let err = tight_compiled.call(&[10], &host).unwrap_err();
        assert_eq!(err, RuntimeError::OutOfFuel);
    }

    #[test]
    fn buffer_lifecycle_and_limit_enforced() {
        let (mut f, bb0, params) = IrFunc::new("buf_ops", vec![Ty::I64], Ty::I64);
        let x = params[0];
        let b = f
            .append_inst(bb0, Some(Ty::OwnedBuf), Op::AllocBuf(x))
            .unwrap();
        let ten = f.append_inst(bb0, Some(Ty::I64), Op::ConstI64(10)).unwrap();
        let sum = f.append_inst(bb0, Some(Ty::I64), Op::Add(x, ten)).unwrap();
        let rmut = f
            .append_inst(bb0, Some(Ty::RefMutBuf), Op::BorrowMut(b))
            .unwrap();
        f.append_inst(
            bb0,
            None,
            Op::BufWrite {
                buf: rmut,
                val: sum,
            },
        );
        let rsh = f
            .append_inst(bb0, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let out = f.append_inst(bb0, Some(Ty::I64), Op::BufRead(rsh)).unwrap();
        f.append_inst(bb0, None, Op::Drop(b));
        f.set_terminator(bb0, Terminator::Return(out));

        let manifest = CapabilityManifest {
            max_live_buffers: 1,
            ..Default::default()
        };
        let verified = VerifiedFunc::from_verified_parts(f.clone(), f, manifest);
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");
        let outcome = compiled
            .call(&[32], &HostBindings::new())
            .expect("execution failed");
        assert_eq!(outcome.return_value, 42);
        assert_eq!(outcome.buffers_allocated, 1);
        assert_eq!(outcome.buffers_dropped, 1);
        assert_eq!(outcome.live_buffers_remaining, 0);

        // Two live buffers when max_live_buffers == 1 must trap.
        let (mut f2, bb0, _) = IrFunc::new("buf_limit", vec![], Ty::I64);
        let c0 = f2.append_inst(bb0, Some(Ty::I64), Op::ConstI64(1)).unwrap();
        let b1 = f2
            .append_inst(bb0, Some(Ty::OwnedBuf), Op::AllocBuf(c0))
            .unwrap();
        let b2 = f2
            .append_inst(bb0, Some(Ty::OwnedBuf), Op::AllocBuf(c0))
            .unwrap();
        f2.append_inst(bb0, None, Op::Drop(b2));
        f2.append_inst(bb0, None, Op::Drop(b1));
        f2.set_terminator(bb0, Terminator::Return(c0));

        let v2 = VerifiedFunc::from_verified_parts(
            f2.clone(),
            f2,
            CapabilityManifest {
                max_live_buffers: 1,
                ..Default::default()
            },
        );
        let c2 = CompiledFunc::compile(&v2).expect("compile failed");
        assert_eq!(
            c2.call(&[], &HostBindings::new()).unwrap_err(),
            RuntimeError::BufferLimitExceeded { max: 1 }
        );
    }

    #[test]
    fn capability_calls_missing_handler_and_panic_caught() {
        let (mut f, bb0, params) = IrFunc::new("cap_test", vec![Ty::I64], Ty::I64);
        let x = params[0];
        let b = f
            .append_inst(bb0, Some(Ty::OwnedBuf), Op::AllocBuf(x))
            .unwrap();
        let rmut = f
            .append_inst(bb0, Some(Ty::RefMutBuf), Op::BorrowMut(b))
            .unwrap();
        let delta = f.append_inst(bb0, Some(Ty::I64), Op::ConstI64(5)).unwrap();
        let cap_res = f
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "add_to_buf".into(),
                    args: vec![rmut, delta],
                },
            )
            .unwrap();
        let rsh = f
            .append_inst(bb0, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let read_back = f.append_inst(bb0, Some(Ty::I64), Op::BufRead(rsh)).unwrap();
        let total = f
            .append_inst(bb0, Some(Ty::I64), Op::Add(cap_res, read_back))
            .unwrap();
        f.append_inst(bb0, None, Op::Drop(b));
        f.set_terminator(bb0, Terminator::Return(total));

        let mut manifest = CapabilityManifest::default();
        manifest.capabilities.insert(
            "add_to_buf".into(),
            CapSig {
                params: vec![Ty::RefMutBuf, Ty::I64],
                ret: Ty::I64,
            },
        );
        let verified = VerifiedFunc::from_verified_parts(f.clone(), f, manifest);
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");

        // 1. Missing handler
        let err = compiled.call(&[10], &HostBindings::new()).unwrap_err();
        assert_eq!(
            err,
            RuntimeError::MissingHostCapabilityHandler {
                cap: "add_to_buf".into()
            }
        );

        // 2. Working handler mutating buffer
        let mut host = HostBindings::new();
        host.register("add_to_buf", |ctx, args| {
            let CapArg::RefMutBuf(idx) = args[0] else {
                return Err("expected RefMutBuf".into());
            };
            let CapArg::I64(delta) = args[1] else {
                return Err("expected I64".into());
            };
            let cur = ctx.read_buf(idx)?;
            let next = cur + delta;
            ctx.write_buf(idx, next)?;
            Ok(next)
        });
        let outcome = compiled.call(&[10], &host).expect("execution failed");
        assert_eq!(outcome.return_value, 30);
        assert_eq!(outcome.capability_calls.get("add_to_buf"), Some(&1));
        assert_eq!(outcome.live_buffers_remaining, 0);

        // 3. Panicking handler is caught cleanly
        let mut panic_host = HostBindings::new();
        panic_host.register("add_to_buf", |_ctx, _args| -> Result<i64, String> {
            panic!("simulated host panic");
        });
        let err = compiled.call(&[10], &panic_host).unwrap_err();
        assert_eq!(err, RuntimeError::HostPanic);
    }

    #[test]
    fn non_sequential_rpo_dominator_order() {
        // bb0 -> bb2 -> bb1, where bb1 uses a value defined in bb2.
        let (mut f, bb0, params) = IrFunc::new("rpo_order", vec![Ty::I64], Ty::I64);
        let x = params[0];
        let (bb1, _) = f.add_block(vec![]);
        let (bb2, _) = f.add_block(vec![]);

        f.set_terminator(
            bb0,
            Terminator::Jump {
                target: bb2,
                args: vec![],
            },
        );
        let ten = f.append_inst(bb2, Some(Ty::I64), Op::ConstI64(10)).unwrap();
        let doubled = f.append_inst(bb2, Some(Ty::I64), Op::Add(x, ten)).unwrap();
        f.set_terminator(
            bb2,
            Terminator::Jump {
                target: bb1,
                args: vec![],
            },
        );
        let two = f.append_inst(bb1, Some(Ty::I64), Op::ConstI64(2)).unwrap();
        let res = f
            .append_inst(bb1, Some(Ty::I64), Op::Mul(doubled, two))
            .unwrap();
        f.set_terminator(bb1, Terminator::Return(res));

        let verified =
            VerifiedFunc::from_verified_parts(f.clone(), f, CapabilityManifest::default());
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");
        let outcome = compiled
            .call(&[5], &HostBindings::new())
            .expect("execution failed");
        assert_eq!(outcome.return_value, 30);
    }

    #[test]
    fn argument_count_mismatch() {
        let (mut f, bb0, params) = IrFunc::new("id", vec![Ty::I64], Ty::I64);
        f.set_terminator(bb0, Terminator::Return(params[0]));
        let verified =
            VerifiedFunc::from_verified_parts(f.clone(), f, CapabilityManifest::default());
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");
        assert_eq!(
            compiled.call(&[], &HostBindings::new()).unwrap_err(),
            RuntimeError::ArgumentCountMismatch {
                expected: 1,
                got: 0
            }
        );
    }
}
