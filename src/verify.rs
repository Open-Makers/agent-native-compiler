use crate::ir::{BlockId, CapabilityManifest, Inst, IrFunc, Op, Terminator, Ty, ValueId};
use crate::{VerifiedFunc, VerifyError};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

struct Loan {
    owner: ValueId,
    is_mut: bool,
    def_pt: usize,
    end_pt: usize,
}

pub fn verify(func: &IrFunc, manifest: &CapabilityManifest) -> Result<VerifiedFunc, VerifyError> {
    // 1. Capability Manifest Validation
    for (cap_name, sig) in &manifest.capabilities {
        if !sig.ret.is_scalar() {
            return Err(VerifyError::InvalidCapabilitySignature {
                cap: cap_name.clone(),
                detail: format!("capability return type must be scalar, got {:?}", sig.ret),
            });
        }
        for (idx, param_ty) in sig.params.iter().enumerate() {
            if *param_ty == Ty::OwnedBuf {
                return Err(VerifyError::InvalidCapabilitySignature {
                    cap: cap_name.clone(),
                    detail: format!("capability parameter {} cannot be OwnedBuf", idx),
                });
            }
        }
    }

    // 2. CFG Structure & Entry/Return Validation
    let num_blocks = func.blocks.len();
    if num_blocks == 0 {
        return Err(VerifyError::EmptyBlocks);
    }

    if !func.ret_ty.is_scalar() || !func.blocks[0].params.iter().all(|(_, ty)| ty.is_scalar()) {
        return Err(VerifyError::InvalidEntrySignature);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let from = BlockId(b_idx as u32);
        let term = block
            .terminator
            .as_ref()
            .ok_or(VerifyError::MissingTerminator { block: from })?;

        let targets: Vec<BlockId> = match term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Branch {
                then_target,
                else_target,
                ..
            } => vec![*then_target, *else_target],
            Terminator::Return(_) => Vec::new(),
        };

        for t in targets {
            let t_idx = t.0 as usize;
            if t_idx >= num_blocks {
                return Err(VerifyError::InvalidBlockTarget { from, target: t });
            }
            if t == BlockId(0) {
                return Err(VerifyError::JumpToEntryBlock { from });
            }
            succs[b_idx].push(t_idx);
            preds[t_idx].push(b_idx);
        }
    }

    // Reachability via BFS starting at BlockId(0)
    let mut reachable = vec![false; num_blocks];
    let mut queue = VecDeque::new();
    reachable[0] = true;
    queue.push_back(0usize);
    while let Some(b) = queue.pop_front() {
        for &s in &succs[b] {
            if !reachable[s] {
                reachable[s] = true;
                queue.push_back(s);
            }
        }
    }
    for (b_idx, &is_reach) in reachable.iter().enumerate() {
        if !is_reach {
            return Err(VerifyError::UnreachableBlock {
                block: BlockId(b_idx as u32),
            });
        }
    }

    // 3. SSA Value Definition Table & Manual Drop Ban
    let mut defs: Vec<Option<(BlockId, Option<u32>)>> = vec![None; func.values.len()];

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(b_idx as u32);

        for &(vid, param_ty) in &block.params {
            let v_idx = vid.0 as usize;
            if v_idx >= func.values.len() {
                return Err(VerifyError::InvalidValueId {
                    block: bid,
                    inst: None,
                    value: vid,
                });
            }
            if param_ty.is_ref() {
                return Err(VerifyError::CrossBlockRefForbidden {
                    block: bid,
                    inst: None,
                    value: vid,
                });
            }
            let table_ty = func.values[v_idx].ty;
            if table_ty != param_ty {
                return Err(VerifyError::TypeMismatch {
                    block: bid,
                    inst: None,
                    detail: format!(
                        "block param {:?} has type {:?}, but value table declares {:?}",
                        vid, param_ty, table_ty
                    ),
                });
            }
            if defs[v_idx].is_some() {
                return Err(VerifyError::DuplicateOrMissingValueDef { value: vid });
            }
            defs[v_idx] = Some((bid, None));
        }

        for (i_idx, inst) in block.insts.iter().enumerate() {
            if matches!(inst.op, Op::Drop(_)) {
                return Err(VerifyError::ManualDropForbidden {
                    block: bid,
                    inst: i_idx as u32,
                });
            }
            if let Some(vid) = inst.result {
                let v_idx = vid.0 as usize;
                if v_idx >= func.values.len() {
                    return Err(VerifyError::InvalidValueId {
                        block: bid,
                        inst: Some(i_idx as u32),
                        value: vid,
                    });
                }
                if defs[v_idx].is_some() {
                    return Err(VerifyError::DuplicateOrMissingValueDef { value: vid });
                }
                defs[v_idx] = Some((bid, Some(i_idx as u32)));
            }
        }
    }

    for (v_idx, def) in defs.iter().enumerate() {
        if def.is_none() {
            return Err(VerifyError::DuplicateOrMissingValueDef {
                value: ValueId(v_idx as u32),
            });
        }
    }

    // 4. Iterative CFG Dominators
    let mut dom: Vec<Vec<bool>> = vec![vec![true; num_blocks]; num_blocks];
    dom[0] = vec![false; num_blocks];
    dom[0][0] = true;

    loop {
        let mut changed = false;
        for b in 1..num_blocks {
            let mut new_dom = vec![true; num_blocks];
            if !preds[b].is_empty() {
                for &p in &preds[b] {
                    for (i, slot) in new_dom.iter_mut().enumerate() {
                        *slot &= dom[p][i];
                    }
                }
            }
            new_dom[b] = true;
            if new_dom != dom[b] {
                dom[b] = new_dom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 5. Instruction & Terminator Type Checking + Dominance & Locality Rules
    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(b_idx as u32);

        for (i_idx, inst) in block.insts.iter().enumerate() {
            let inst_idx = i_idx as u32;
            let expected_res: Option<Ty> = match &inst.op {
                Op::ConstI64(_) => Some(Ty::I64),
                Op::ConstBool(_) => Some(Ty::Bool),
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Rem(a, b)
                | Op::BitAnd(a, b) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    let tb = check_use(func, &defs, &dom, bid, Some(inst_idx), *b)?;
                    if ta != Ty::I64 || tb != Ty::I64 {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "arithmetic op requires (I64, I64), got ({:?}, {:?})",
                                ta, tb
                            ),
                        });
                    }
                    Some(Ty::I64)
                }
                Op::Select {
                    cond,
                    then_val,
                    else_val,
                } => {
                    let t_cond = check_use(func, &defs, &dom, bid, Some(inst_idx), *cond)?;
                    let t_then = check_use(func, &defs, &dom, bid, Some(inst_idx), *then_val)?;
                    let t_else = check_use(func, &defs, &dom, bid, Some(inst_idx), *else_val)?;
                    if t_cond != Ty::Bool || !t_then.is_scalar() || t_then != t_else {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "Select requires (Bool, T, T) for scalar T, got ({:?}, {:?}, {:?})",
                                t_cond, t_then, t_else
                            ),
                        });
                    }
                    Some(t_then)
                }
                Op::Eq(a, b) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    let tb = check_use(func, &defs, &dom, bid, Some(inst_idx), *b)?;
                    if !((ta == Ty::I64 && tb == Ty::I64) || (ta == Ty::Bool && tb == Ty::Bool)) {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "Eq requires (I64, I64) or (Bool, Bool), got ({:?}, {:?})",
                                ta, tb
                            ),
                        });
                    }
                    Some(Ty::Bool)
                }
                Op::Lt(a, b) | Op::Gt(a, b) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    let tb = check_use(func, &defs, &dom, bid, Some(inst_idx), *b)?;
                    if ta != Ty::I64 || tb != Ty::I64 {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "comparison op requires (I64, I64), got ({:?}, {:?})",
                                ta, tb
                            ),
                        });
                    }
                    Some(Ty::Bool)
                }
                Op::AllocBuf(a) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    if ta != Ty::I64 {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("AllocBuf requires I64, got {:?}", ta),
                        });
                    }
                    Some(Ty::OwnedBuf)
                }
                Op::Move(a) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    if ta != Ty::OwnedBuf {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("Move requires OwnedBuf, got {:?}", ta),
                        });
                    }
                    Some(Ty::OwnedBuf)
                }
                Op::BorrowShared(a) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    if ta != Ty::OwnedBuf {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("BorrowShared requires OwnedBuf, got {:?}", ta),
                        });
                    }
                    Some(Ty::RefBuf)
                }
                Op::BorrowMut(a) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    if ta != Ty::OwnedBuf {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("BorrowMut requires OwnedBuf, got {:?}", ta),
                        });
                    }
                    Some(Ty::RefMutBuf)
                }
                Op::BufRead(a) => {
                    let ta = check_use(func, &defs, &dom, bid, Some(inst_idx), *a)?;
                    if ta != Ty::RefBuf && ta != Ty::RefMutBuf {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("BufRead requires RefBuf or RefMutBuf, got {:?}", ta),
                        });
                    }
                    Some(Ty::I64)
                }
                Op::BufWrite { buf, val } => {
                    let tbuf = check_use(func, &defs, &dom, bid, Some(inst_idx), *buf)?;
                    let tval = check_use(func, &defs, &dom, bid, Some(inst_idx), *val)?;
                    if tbuf != Ty::RefMutBuf || tval != Ty::I64 {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "BufWrite requires (RefMutBuf, I64), got ({:?}, {:?})",
                                tbuf, tval
                            ),
                        });
                    }
                    None
                }
                Op::CallCap { cap, args } => {
                    let mut arg_tys = Vec::with_capacity(args.len());
                    for &arg in args {
                        arg_tys.push(check_use(func, &defs, &dom, bid, Some(inst_idx), arg)?);
                    }
                    let sig = manifest.capabilities.get(cap).ok_or_else(|| {
                        VerifyError::UndeclaredCapability {
                            block: bid,
                            inst: inst_idx,
                            cap: cap.clone(),
                        }
                    })?;
                    if arg_tys.len() != sig.params.len() {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!(
                                "capability '{}' expects {} args, got {}",
                                cap,
                                sig.params.len(),
                                arg_tys.len()
                            ),
                        });
                    }
                    for (k, (&got_ty, &exp_ty)) in arg_tys.iter().zip(sig.params.iter()).enumerate()
                    {
                        if got_ty != exp_ty {
                            return Err(VerifyError::TypeMismatch {
                                block: bid,
                                inst: Some(inst_idx),
                                detail: format!(
                                    "capability '{}' arg {} expects {:?}, got {:?}",
                                    cap, k, exp_ty, got_ty
                                ),
                            });
                        }
                    }
                    Some(sig.ret)
                }
                Op::Drop(_) => {
                    return Err(VerifyError::ManualDropForbidden {
                        block: bid,
                        inst: inst_idx,
                    });
                }
            };

            match (expected_res, inst.result) {
                (Some(exp), Some(res_id)) => {
                    let got = func.values[res_id.0 as usize].ty;
                    if got != exp {
                        return Err(VerifyError::TypeMismatch {
                            block: bid,
                            inst: Some(inst_idx),
                            detail: format!("instruction result expects {:?}, got {:?}", exp, got),
                        });
                    }
                }
                (Some(exp), None) => {
                    return Err(VerifyError::TypeMismatch {
                        block: bid,
                        inst: Some(inst_idx),
                        detail: format!("instruction must produce a {:?} result", exp),
                    });
                }
                (None, Some(res_id)) => {
                    return Err(VerifyError::TypeMismatch {
                        block: bid,
                        inst: Some(inst_idx),
                        detail: format!(
                            "instruction produces no value, but got result {:?}",
                            res_id
                        ),
                    });
                }
                (None, None) => {}
            }
        }

        let term = block
            .terminator
            .as_ref()
            .expect("missing terminators already rejected");

        match term {
            Terminator::Return(v) => {
                let got = check_use(func, &defs, &dom, bid, None, *v)?;
                if got != func.ret_ty {
                    return Err(VerifyError::InvalidReturnType {
                        expected: func.ret_ty,
                        got,
                        block: bid,
                    });
                }
            }
            Terminator::Jump { target, args } => {
                check_edge_args(func, &defs, &dom, bid, *target, args)?;
            }
            Terminator::Branch {
                cond,
                then_target,
                then_args,
                else_target,
                else_args,
            } => {
                let cond_ty = check_use(func, &defs, &dom, bid, None, *cond)?;
                if cond_ty != Ty::Bool {
                    return Err(VerifyError::TypeMismatch {
                        block: bid,
                        inst: None,
                        detail: format!("Branch condition requires Bool, got {:?}", cond_ty),
                    });
                }
                check_edge_args(func, &defs, &dom, bid, *then_target, then_args)?;
                check_edge_args(func, &defs, &dom, bid, *else_target, else_args)?;
            }
        }
    }

    // 6. Per-Block Ownership, Non-Lexical Loan Intervals, and Auto-Drop Elaboration
    let mut elaborated = func.clone();

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(b_idx as u32);
        let n = block.insts.len();

        let mut owned_in_block: Vec<ValueId> = Vec::new();
        for &(vid, ty) in &block.params {
            if ty == Ty::OwnedBuf {
                owned_in_block.push(vid);
            }
        }
        for inst in &block.insts {
            if let Some(vid) = inst.result
                && func.values[vid.0 as usize].ty == Ty::OwnedBuf
            {
                owned_in_block.push(vid);
            }
        }

        let mut loans: Vec<Loan> = Vec::new();
        let mut loan_by_ref: BTreeMap<ValueId, usize> = BTreeMap::new();

        for (p, inst) in block.insts.iter().enumerate() {
            match &inst.op {
                Op::BorrowShared(owner) => {
                    let ref_val = inst.result.expect("BorrowShared verified to have result");
                    let idx = loans.len();
                    loans.push(Loan {
                        owner: *owner,
                        is_mut: false,
                        def_pt: p,
                        end_pt: p,
                    });
                    loan_by_ref.insert(ref_val, idx);
                }
                Op::BorrowMut(owner) => {
                    let ref_val = inst.result.expect("BorrowMut verified to have result");
                    let idx = loans.len();
                    loans.push(Loan {
                        owner: *owner,
                        is_mut: true,
                        def_pt: p,
                        end_pt: p,
                    });
                    loan_by_ref.insert(ref_val, idx);
                }
                Op::BufRead(r) => {
                    if let Some(&idx) = loan_by_ref.get(r) {
                        loans[idx].end_pt = loans[idx].end_pt.max(p);
                    }
                }
                Op::BufWrite { buf, .. } => {
                    if let Some(&idx) = loan_by_ref.get(buf) {
                        loans[idx].end_pt = loans[idx].end_pt.max(p);
                    }
                }
                Op::CallCap { args, .. } => {
                    let mut seen_mut_refs: BTreeSet<ValueId> = BTreeSet::new();
                    for &arg in args {
                        if let Some(&idx) = loan_by_ref.get(&arg) {
                            loans[idx].end_pt = loans[idx].end_pt.max(p);
                            if loans[idx].is_mut && !seen_mut_refs.insert(arg) {
                                return Err(VerifyError::ConflictingBorrow {
                                    block: bid,
                                    inst: Some(p as u32),
                                    owner: loans[idx].owner,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Loan vs Loan conflicts (NLL)
        for i in 0..loans.len() {
            for j in (i + 1)..loans.len() {
                let l1 = &loans[i];
                let l2 = &loans[j];
                if l1.owner == l2.owner {
                    let overlaps = l1.def_pt <= l2.end_pt && l2.def_pt <= l1.end_pt;
                    if overlaps && (l1.is_mut || l2.is_mut) {
                        return Err(VerifyError::ConflictingBorrow {
                            block: bid,
                            inst: Some(l1.def_pt.max(l2.def_pt) as u32),
                            owner: l1.owner,
                        });
                    }
                }
            }
        }

        // Moves, Use-After-Move, Symmetric Branch Moves, and Move-While-Borrowed
        let mut consumed_at: BTreeMap<ValueId, usize> = BTreeMap::new();

        for (p, inst) in block.insts.iter().enumerate() {
            match &inst.op {
                Op::Move(owner) => {
                    if consumed_at.contains_key(owner) {
                        return Err(VerifyError::UseAfterMove {
                            block: bid,
                            inst: Some(p as u32),
                            value: *owner,
                        });
                    }
                    if loans
                        .iter()
                        .any(|l| l.owner == *owner && l.def_pt < p && l.end_pt >= p)
                    {
                        return Err(VerifyError::MoveWhileBorrowed {
                            block: bid,
                            inst: Some(p as u32),
                            owner: *owner,
                        });
                    }
                    consumed_at.insert(*owner, p);
                }
                Op::BorrowShared(owner) | Op::BorrowMut(owner) => {
                    if let Some(&move_pt) = consumed_at.get(owner)
                        && p >= move_pt
                    {
                        return Err(VerifyError::UseAfterMove {
                            block: bid,
                            inst: Some(p as u32),
                            value: *owner,
                        });
                    }
                }
                _ => {}
            }
        }

        let term = block
            .terminator
            .as_ref()
            .expect("missing terminators already rejected");

        match term {
            Terminator::Return(_) => {}
            Terminator::Jump { args, .. } => {
                let mut seen_in_jump = BTreeSet::new();
                for &arg in args {
                    if func.values[arg.0 as usize].ty == Ty::OwnedBuf {
                        if consumed_at.contains_key(&arg) || !seen_in_jump.insert(arg) {
                            return Err(VerifyError::UseAfterMove {
                                block: bid,
                                inst: None,
                                value: arg,
                            });
                        }
                        consumed_at.insert(arg, n);
                    }
                }
            }
            Terminator::Branch {
                then_args,
                else_args,
                ..
            } => {
                let then_owned: Vec<ValueId> = then_args
                    .iter()
                    .copied()
                    .filter(|&v| func.values[v.0 as usize].ty == Ty::OwnedBuf)
                    .collect();
                let else_owned: Vec<ValueId> = else_args
                    .iter()
                    .copied()
                    .filter(|&v| func.values[v.0 as usize].ty == Ty::OwnedBuf)
                    .collect();

                let mut then_set = BTreeSet::new();
                for &o in &then_owned {
                    if consumed_at.contains_key(&o) || !then_set.insert(o) {
                        return Err(VerifyError::UseAfterMove {
                            block: bid,
                            inst: None,
                            value: o,
                        });
                    }
                }

                let mut else_set = BTreeSet::new();
                for &o in &else_owned {
                    if consumed_at.contains_key(&o) || !else_set.insert(o) {
                        return Err(VerifyError::UseAfterMove {
                            block: bid,
                            inst: None,
                            value: o,
                        });
                    }
                }

                for &o in &then_owned {
                    if !else_set.contains(&o) {
                        return Err(VerifyError::AsymmetricBranchMove {
                            block: bid,
                            value: o,
                        });
                    }
                }
                for &o in &else_owned {
                    if !then_set.contains(&o) {
                        return Err(VerifyError::AsymmetricBranchMove {
                            block: bid,
                            value: o,
                        });
                    }
                }

                for &o in &then_owned {
                    consumed_at.insert(o, n);
                }
            }
        }

        // Auto-Drop Elaboration in LIFO order
        for &owner in owned_in_block.iter().rev() {
            if !consumed_at.contains_key(&owner) {
                elaborated.blocks[b_idx].insts.push(Inst {
                    result: None,
                    op: Op::Drop(owner),
                    source_inst: None,
                });
            }
        }
    }

    Ok(VerifiedFunc::from_verified_parts(
        func.clone(),
        elaborated,
        manifest.clone(),
    ))
}

fn check_use(
    func: &IrFunc,
    defs: &[Option<(BlockId, Option<u32>)>],
    dom: &[Vec<bool>],
    bid: BlockId,
    inst: Option<u32>,
    v: ValueId,
) -> Result<Ty, VerifyError> {
    let v_idx = v.0 as usize;
    if v_idx >= func.values.len() {
        return Err(VerifyError::InvalidValueId {
            block: bid,
            inst,
            value: v,
        });
    }
    let (def_block, def_inst) = defs[v_idx].expect("all values verified to have a definition");
    let ty = func.values[v_idx].ty;

    if ty.is_ref() && (inst.is_none() || def_block != bid) {
        return Err(VerifyError::CrossBlockRefForbidden {
            block: bid,
            inst,
            value: v,
        });
    }
    if ty == Ty::OwnedBuf && def_block != bid {
        return Err(VerifyError::ImplicitCrossBlockOwnedUse {
            block: bid,
            inst,
            value: v,
        });
    }

    if def_block == bid {
        if let (Some(di), Some(ui)) = (def_inst, inst)
            && di >= ui
        {
            return Err(VerifyError::ValueDoesNotDominateUse {
                block: bid,
                inst,
                value: v,
            });
        }
    } else if !dom[bid.0 as usize][def_block.0 as usize] {
        return Err(VerifyError::ValueDoesNotDominateUse {
            block: bid,
            inst,
            value: v,
        });
    }

    Ok(ty)
}

fn check_edge_args(
    func: &IrFunc,
    defs: &[Option<(BlockId, Option<u32>)>],
    dom: &[Vec<bool>],
    from: BlockId,
    target: BlockId,
    args: &[ValueId],
) -> Result<(), VerifyError> {
    let target_params = &func.blocks[target.0 as usize].params;
    let mut arg_tys = Vec::with_capacity(args.len());
    for &arg in args {
        arg_tys.push(check_use(func, defs, dom, from, None, arg)?);
    }
    if arg_tys.len() != target_params.len() {
        return Err(VerifyError::TypeMismatch {
            block: from,
            inst: None,
            detail: format!(
                "edge to {:?} expects {} args, got {}",
                target,
                target_params.len(),
                arg_tys.len()
            ),
        });
    }
    for (k, (&got_ty, &(_, exp_ty))) in arg_tys.iter().zip(target_params.iter()).enumerate() {
        if got_ty != exp_ty {
            return Err(VerifyError::TypeMismatch {
                block: from,
                inst: None,
                detail: format!(
                    "edge to {:?} arg {} expects {:?}, got {:?}",
                    target, k, exp_ty, got_ty
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CapSig;

    fn empty_manifest() -> CapabilityManifest {
        CapabilityManifest::default()
    }

    #[test]
    fn valid_borrow_write_read_and_lifo_drops() {
        let (mut func, entry, _) = IrFunc::new("lifo_drops", vec![], Ty::I64);
        let c1 = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(10))
            .unwrap();
        let c2 = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(20))
            .unwrap();
        let b1 = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c1))
            .unwrap();
        let b2 = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c2))
            .unwrap();
        let rmut = func
            .append_inst(entry, Some(Ty::RefMutBuf), Op::BorrowMut(b1))
            .unwrap();
        func.append_inst(entry, None, Op::BufWrite { buf: rmut, val: c2 });
        let v1 = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(rmut))
            .unwrap();
        let rsh = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b2))
            .unwrap();
        let v2 = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(rsh))
            .unwrap();
        let sum = func
            .append_inst(entry, Some(Ty::I64), Op::Add(v1, v2))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(sum));

        let verified = verify(&func, &empty_manifest()).expect("should verify");
        let insts = &verified.ir().blocks[0].insts;
        let n = insts.len();
        assert_eq!(insts[n - 2].op, Op::Drop(b2));
        assert_eq!(insts[n - 2].source_inst, None);
        assert_eq!(insts[n - 1].op, Op::Drop(b1));
        assert_eq!(insts[n - 1].source_inst, None);
    }

    #[test]
    fn sequential_nll_mut_then_shared_is_valid() {
        let (mut func, entry, _) = IrFunc::new("nll_seq", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let rmut = func
            .append_inst(entry, Some(Ty::RefMutBuf), Op::BorrowMut(b))
            .unwrap();
        func.append_inst(entry, None, Op::BufWrite { buf: rmut, val: c });
        let rsh = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let v = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(rsh))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(v));

        assert!(verify(&func, &empty_manifest()).is_ok());
    }

    #[test]
    fn overlapping_mut_and_shared_borrows_rejected() {
        let (mut func, entry, _) = IrFunc::new("nll_conflict", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let rmut = func
            .append_inst(entry, Some(Ty::RefMutBuf), Op::BorrowMut(b))
            .unwrap();
        let rsh = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        func.append_inst(entry, None, Op::BufWrite { buf: rmut, val: c });
        let v = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(rsh))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(v));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::ConflictingBorrow {
                block: entry,
                inst: Some(3),
                owner: b,
            }
        );
    }

    #[test]
    fn overlapping_shared_borrows_allowed() {
        let (mut func, entry, _) = IrFunc::new("shared_ok", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(5))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let r1 = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let r2 = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let v1 = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(r1))
            .unwrap();
        let v2 = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(r2))
            .unwrap();
        let sum = func
            .append_inst(entry, Some(Ty::I64), Op::Add(v1, v2))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(sum));

        assert!(verify(&func, &empty_manifest()).is_ok());
    }

    #[test]
    fn use_after_move_rejected() {
        let (mut func, entry, _) = IrFunc::new("uam", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(0))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let _b2 = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::Move(b))
            .unwrap();
        let r = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let v = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(r))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(v));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::UseAfterMove {
                block: entry,
                inst: Some(3),
                value: b,
            }
        );
    }

    #[test]
    fn move_while_borrowed_rejected() {
        let (mut func, entry, _) = IrFunc::new("mwb", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(0))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let r = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let _b2 = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::Move(b))
            .unwrap();
        let v = func
            .append_inst(entry, Some(Ty::I64), Op::BufRead(r))
            .unwrap();
        func.set_terminator(entry, Terminator::Return(v));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::MoveWhileBorrowed {
                block: entry,
                inst: Some(3),
                owner: b,
            }
        );
    }

    #[test]
    fn symmetric_branch_ownership_transfer_and_merge_drop() {
        let (mut func, entry, params) = IrFunc::new("sym_branch", vec![Ty::Bool], Ty::I64);
        let cond = params[0];
        let c0 = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(7))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c0))
            .unwrap();

        let (then_bb, then_p) = func.add_block(vec![Ty::OwnedBuf]);
        let (else_bb, else_p) = func.add_block(vec![Ty::OwnedBuf]);
        let (merge_bb, merge_p) = func.add_block(vec![Ty::OwnedBuf]);

        func.set_terminator(
            entry,
            Terminator::Branch {
                cond,
                then_target: then_bb,
                then_args: vec![b],
                else_target: else_bb,
                else_args: vec![b],
            },
        );
        func.set_terminator(
            then_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![then_p[0]],
            },
        );
        func.set_terminator(
            else_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![else_p[0]],
            },
        );

        let r = func
            .append_inst(merge_bb, Some(Ty::RefBuf), Op::BorrowShared(merge_p[0]))
            .unwrap();
        let v = func
            .append_inst(merge_bb, Some(Ty::I64), Op::BufRead(r))
            .unwrap();
        func.set_terminator(merge_bb, Terminator::Return(v));

        let verified = verify(&func, &empty_manifest()).expect("symmetric transfer should verify");
        assert!(
            !verified.ir().blocks[entry.0 as usize]
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Drop(_)))
        );
        assert!(
            !verified.ir().blocks[then_bb.0 as usize]
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Drop(_)))
        );
        assert!(
            !verified.ir().blocks[else_bb.0 as usize]
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Drop(_)))
        );
        assert_eq!(
            verified.ir().blocks[merge_bb.0 as usize]
                .insts
                .last()
                .map(|i| &i.op),
            Some(&Op::Drop(merge_p[0]))
        );
    }

    #[test]
    fn asymmetric_branch_move_rejected() {
        let (mut func, entry, params) = IrFunc::new("asym_branch", vec![Ty::Bool], Ty::I64);
        let cond = params[0];
        let c0 = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c0))
            .unwrap();

        let (then_bb, _) = func.add_block(vec![Ty::OwnedBuf]);
        let (else_bb, _) = func.add_block(vec![]);

        func.set_terminator(
            entry,
            Terminator::Branch {
                cond,
                then_target: then_bb,
                then_args: vec![b],
                else_target: else_bb,
                else_args: vec![],
            },
        );
        func.set_terminator(then_bb, Terminator::Return(c0));
        func.set_terminator(else_bb, Terminator::Return(c0));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::AsymmetricBranchMove {
                block: entry,
                value: b,
            }
        );
    }

    #[test]
    fn cross_block_ref_rejected() {
        let (mut func, entry, _) = IrFunc::new("cross_ref", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let r = func
            .append_inst(entry, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let (next_bb, _) = func.add_block(vec![]);
        func.set_terminator(
            entry,
            Terminator::Jump {
                target: next_bb,
                args: vec![],
            },
        );
        let v = func
            .append_inst(next_bb, Some(Ty::I64), Op::BufRead(r))
            .unwrap();
        func.set_terminator(next_bb, Terminator::Return(v));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::CrossBlockRefForbidden {
                block: next_bb,
                inst: Some(0),
                value: r,
            }
        );
    }

    #[test]
    fn implicit_cross_block_owned_use_rejected() {
        let (mut func, entry, _) = IrFunc::new("cross_owned", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        let (next_bb, _) = func.add_block(vec![]);
        func.set_terminator(
            entry,
            Terminator::Jump {
                target: next_bb,
                args: vec![],
            },
        );
        let r = func
            .append_inst(next_bb, Some(Ty::RefBuf), Op::BorrowShared(b))
            .unwrap();
        let v = func
            .append_inst(next_bb, Some(Ty::I64), Op::BufRead(r))
            .unwrap();
        func.set_terminator(next_bb, Terminator::Return(v));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::ImplicitCrossBlockOwnedUse {
                block: next_bb,
                inst: Some(0),
                value: b,
            }
        );
    }

    #[test]
    fn undeclared_capability_rejected() {
        let (mut func, entry, _) = IrFunc::new("bad_cap", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let res = func
            .append_inst(
                entry,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "net.send".to_string(),
                    args: vec![c],
                },
            )
            .unwrap();
        func.set_terminator(entry, Terminator::Return(res));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::UndeclaredCapability {
                block: entry,
                inst: 1,
                cap: "net.send".to_string(),
            }
        );

        let mut manifest = empty_manifest();
        manifest.capabilities.insert(
            "net.send".to_string(),
            CapSig {
                params: vec![Ty::I64],
                ret: Ty::I64,
            },
        );
        assert!(verify(&func, &manifest).is_ok());
    }

    #[test]
    fn manual_drop_rejected() {
        let (mut func, entry, _) = IrFunc::new("manual_drop", vec![], Ty::I64);
        let c = func
            .append_inst(entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let b = func
            .append_inst(entry, Some(Ty::OwnedBuf), Op::AllocBuf(c))
            .unwrap();
        func.append_inst(entry, None, Op::Drop(b));
        func.set_terminator(entry, Terminator::Return(c));

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::ManualDropForbidden {
                block: entry,
                inst: 2,
            }
        );
    }

    #[test]
    fn jump_to_entry_block_rejected() {
        let (mut func, entry, _) = IrFunc::new("jump_entry", vec![], Ty::I64);
        func.set_terminator(
            entry,
            Terminator::Jump {
                target: entry,
                args: vec![],
            },
        );

        assert_eq!(
            verify(&func, &empty_manifest()).unwrap_err(),
            VerifyError::JumpToEntryBlock { from: entry }
        );
    }
}
