use crate::VerifiedFunc;
use crate::ir::{BasicBlock, BlockId, Inst, IrFunc, Op, Terminator, Ty, ValueId};
use std::fmt::Write as _;

fn fmt_ty(ty: Ty) -> &'static str {
    match ty {
        Ty::I64 => "i64",
        Ty::Bool => "bool",
        Ty::OwnedBuf => "OwnedBuf",
        Ty::RefBuf => "&Buf",
        Ty::RefMutBuf => "&mut Buf",
    }
}

fn fmt_val(v: ValueId) -> String {
    format!("v{}", v.0)
}

fn fmt_block(b: BlockId) -> String {
    format!("bb{}", b.0)
}

fn fmt_params(params: &[(ValueId, Ty)]) -> String {
    params
        .iter()
        .map(|(id, ty)| format!("{}: {}", fmt_val(*id), fmt_ty(*ty)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_args(args: &[ValueId]) -> String {
    args.iter()
        .map(|v| fmt_val(*v))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_target(target: BlockId, args: &[ValueId]) -> String {
    if args.is_empty() {
        fmt_block(target)
    } else {
        format!("{}({})", fmt_block(target), fmt_args(args))
    }
}

fn fmt_block_header(idx: usize, bb: &BasicBlock) -> String {
    if idx == 0 || bb.params.is_empty() {
        format!("bb{idx}:")
    } else {
        format!("bb{idx}({}):", fmt_params(&bb.params))
    }
}

fn fmt_op(op: &Op) -> String {
    match op {
        Op::ConstI64(n) => format!("const {n}"),
        Op::ConstBool(b) => format!("const {b}"),
        Op::Add(a, b) => format!("add({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Sub(a, b) => format!("sub({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Mul(a, b) => format!("mul({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Div(a, b) => format!("div({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Rem(a, b) => format!("rem({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::BitAnd(a, b) => format!("bit_and({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "select({}, {}, {})",
            fmt_val(*cond),
            fmt_val(*then_val),
            fmt_val(*else_val)
        ),
        Op::Eq(a, b) => format!("eq({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Lt(a, b) => format!("lt({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::Gt(a, b) => format!("gt({}, {})", fmt_val(*a), fmt_val(*b)),
        Op::AllocBuf(a) => format!("alloc_buf({})", fmt_val(*a)),
        Op::Move(a) => format!("move({})", fmt_val(*a)),
        Op::BorrowShared(a) => format!("&{}", fmt_val(*a)),
        Op::BorrowMut(a) => format!("&mut {}", fmt_val(*a)),
        Op::BufRead(a) => format!("buf_read({})", fmt_val(*a)),
        Op::BufWrite { buf, val } => format!("buf_write({}, {})", fmt_val(*buf), fmt_val(*val)),
        Op::CallCap { cap, args } => {
            format!("call_cap \"{}\"({})", cap.escape_default(), fmt_args(args))
        }
        Op::Drop(a) => format!("drop({})", fmt_val(*a)),
    }
}

fn fmt_inst(func: &IrFunc, inst: &Inst) -> String {
    let rhs = fmt_op(&inst.op);
    let mut line = match inst.result {
        Some(res) => {
            let ty = func.val_ty(res).map(fmt_ty).unwrap_or("?");
            format!("let {}: {} = {};", fmt_val(res), ty, rhs)
        }
        None => format!("{rhs};"),
    };
    if matches!(inst.op, Op::Drop(_)) && inst.source_inst.is_none() {
        line.push_str(" // [auto-drop]");
    }
    line
}

fn fmt_terminator(term: Option<&Terminator>) -> String {
    match term {
        Some(Terminator::Return(v)) => format!("return {};", fmt_val(*v)),
        Some(Terminator::Jump { target, args }) => {
            format!("jump {};", fmt_target(*target, args))
        }
        Some(Terminator::Branch {
            cond,
            then_target,
            then_args,
            else_target,
            else_args,
        }) => format!(
            "branch {} ? {} : {};",
            fmt_val(*cond),
            fmt_target(*then_target, then_args),
            fmt_target(*else_target, else_args)
        ),
        None => "// <missing terminator>".to_string(),
    }
}

fn escape_dot_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn fmt_ident_or_quoted(s: &str) -> String {
    let is_safe_ident = !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.');
    if is_safe_ident {
        s.to_string()
    } else {
        format!("\"{}\"", s.escape_default())
    }
}

pub fn render_pseudocode(func: &IrFunc) -> String {
    let mut out = String::new();
    let entry_params = func
        .blocks
        .first()
        .map(|bb| fmt_params(&bb.params))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "fn {}({}) -> {} {{",
        fmt_ident_or_quoted(&func.name),
        entry_params,
        fmt_ty(func.ret_ty)
    );

    for (idx, bb) in func.blocks.iter().enumerate() {
        let _ = writeln!(out, "  {}", fmt_block_header(idx, bb));
        for inst in &bb.insts {
            let _ = writeln!(out, "    {}", fmt_inst(func, inst));
        }
        let _ = writeln!(out, "    {}", fmt_terminator(bb.terminator.as_ref()));
    }

    out.push_str("}\n");
    out
}

pub fn render_verified_pseudocode(verified: &VerifiedFunc) -> String {
    let manifest = verified.manifest();
    let caps = manifest
        .capabilities
        .keys()
        .map(|k| fmt_ident_or_quoted(k))
        .collect::<Vec<_>>()
        .join(", ");
    let mut out = format!(
        "// [verified] capabilities: [{}], max_fuel: {}, max_live_buffers: {}\n",
        caps, manifest.max_fuel, manifest.max_live_buffers
    );
    out.push_str(&render_pseudocode(verified.ir()));
    out
}

pub fn render_dot(func: &IrFunc) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "digraph \"{}\" {{", escape_dot_str(&func.name));
    out.push_str("  rankdir=TB;\n");
    out.push_str("  node [shape=box, fontname=\"monospace\"];\n");

    for (idx, bb) in func.blocks.iter().enumerate() {
        let mut label = String::new();
        label.push_str(&escape_dot_str(&fmt_block_header(idx, bb)));
        label.push_str("\\l");
        for inst in &bb.insts {
            label.push_str(&escape_dot_str(&fmt_inst(func, inst)));
            label.push_str("\\l");
        }
        label.push_str(&escape_dot_str(&fmt_terminator(bb.terminator.as_ref())));
        label.push_str("\\l");
        let _ = writeln!(out, "  bb{idx} [label=\"{label}\"];");
    }

    for (idx, bb) in func.blocks.iter().enumerate() {
        match bb.terminator.as_ref() {
            Some(Terminator::Jump { target, .. }) => {
                let _ = writeln!(out, "  bb{idx} -> {};", fmt_block(*target));
            }
            Some(Terminator::Branch {
                then_target,
                else_target,
                ..
            }) => {
                let _ = writeln!(
                    out,
                    "  bb{idx} -> {} [label=\"then\"];",
                    fmt_block(*then_target)
                );
                let _ = writeln!(
                    out,
                    "  bb{idx} -> {} [label=\"else\"];",
                    fmt_block(*else_target)
                );
            }
            Some(Terminator::Return(_)) | None => {}
        }
    }

    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CapSig, CapabilityManifest, Inst};
    use std::collections::BTreeMap;

    fn sample_func() -> IrFunc {
        let (mut f, bb0, params) = IrFunc::new("compute", vec![Ty::I64, Ty::Bool], Ty::I64);
        let x = params[0];
        let cond = params[1];

        let buf = f
            .append_inst(bb0, Some(Ty::OwnedBuf), Op::AllocBuf(x))
            .unwrap();
        let (bb1, bb1_params) = f.add_block(vec![Ty::OwnedBuf]);
        let (bb2, _) = f.add_block(vec![]);

        f.set_terminator(
            bb0,
            Terminator::Branch {
                cond,
                then_target: bb1,
                then_args: vec![buf],
                else_target: bb2,
                else_args: vec![],
            },
        );

        let b_in = bb1_params[0];
        let r = f
            .append_inst(bb1, Some(Ty::RefBuf), Op::BorrowShared(b_in))
            .unwrap();
        let v = f.append_inst(bb1, Some(Ty::I64), Op::BufRead(r)).unwrap();
        // Verifier-synthesized drop has source_inst: None.
        f.blocks[bb1.0 as usize].insts.push(Inst {
            result: None,
            op: Op::Drop(b_in),
            source_inst: None,
        });
        f.set_terminator(bb1, Terminator::Return(v));

        let c = f.append_inst(bb2, Some(Ty::I64), Op::ConstI64(0)).unwrap();
        f.set_terminator(bb2, Terminator::Return(c));
        f
    }

    #[test]
    fn pseudocode_is_deterministic_and_marks_auto_drop() {
        let f = sample_func();
        let first = render_pseudocode(&f);
        let second = render_pseudocode(&f);
        assert_eq!(first, second);

        assert!(first.starts_with("fn compute(v0: i64, v1: bool) -> i64 {\n"));
        assert!(first.contains("  bb0:\n"));
        assert!(first.contains("  bb1(v3: OwnedBuf):\n"));
        assert!(first.contains("  bb2:\n"));
        assert!(first.contains("    let v2: OwnedBuf = alloc_buf(v0);\n"));
        assert!(first.contains("    branch v1 ? bb1(v2) : bb2;\n"));
        assert!(first.contains("    let v4: &Buf = &v3;\n"));
        assert!(first.contains("    let v5: i64 = buf_read(v4);\n"));
        assert!(first.contains("    drop(v3); // [auto-drop]\n"));
        assert!(first.ends_with("}\n"));
    }

    #[test]
    fn verified_pseudocode_prepends_manifest_header() {
        let f = sample_func();
        let mut capabilities = BTreeMap::new();
        capabilities.insert(
            "io.log".to_string(),
            CapSig {
                params: vec![Ty::I64],
                ret: Ty::I64,
            },
        );
        capabilities.insert(
            "audit".to_string(),
            CapSig {
                params: vec![],
                ret: Ty::Bool,
            },
        );
        let manifest = CapabilityManifest {
            capabilities,
            max_fuel: 5000,
            max_live_buffers: 8,
        };
        let verified = VerifiedFunc::from_verified_parts(f.clone(), f.clone(), manifest);
        let rendered = render_verified_pseudocode(&verified);

        let expected_header =
            "// [verified] capabilities: [audit, io.log], max_fuel: 5000, max_live_buffers: 8\n";
        assert!(rendered.starts_with(expected_header));
        assert_eq!(&rendered[expected_header.len()..], render_pseudocode(&f));
    }

    #[test]
    fn dot_renders_nodes_edges_and_escapes_special_chars() {
        let (mut f, bb0, params) = IrFunc::new("fn\"quote\\slash", vec![Ty::I64], Ty::I64);
        let x = params[0];
        let res = f
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "cap\"name\\x".to_string(),
                    args: vec![x],
                },
            )
            .unwrap();
        let (bb1, _) = f.add_block(vec![]);
        f.set_terminator(
            bb0,
            Terminator::Jump {
                target: bb1,
                args: vec![],
            },
        );
        f.set_terminator(bb1, Terminator::Return(res));

        let dot = render_dot(&f);
        assert_eq!(dot, render_dot(&f));
        assert!(dot.starts_with("digraph \"fn\\\"quote\\\\slash\" {\n"));
        assert!(dot.contains("  rankdir=TB;\n"));
        assert!(dot.contains("  node [shape=box, fontname=\"monospace\"];\n"));
        assert!(dot.contains("  bb0 [label=\"bb0:\\l"));
        assert!(dot.contains("call_cap \\\"cap\\\\\\\"name\\\\\\\\x\\\"(v0);\\l"));
        assert!(dot.contains("  bb0 -> bb1;\n"));
        assert!(dot.contains("  bb1 [label=\"bb1:\\lreturn v1;\\l\"];\n"));
        assert!(dot.ends_with("}\n"));

        let branch_dot = render_dot(&sample_func());
        assert!(branch_dot.contains("  bb0 -> bb1 [label=\"then\"];\n"));
        assert!(branch_dot.contains("  bb0 -> bb2 [label=\"else\"];\n"));
    }
}
