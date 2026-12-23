use crate::RuntimeError;
use crate::ir::{IrFunc, Op, Ty};
use crate::jit::{CompiledFunc, HostBindings};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Divergence {
    pub inputs: Vec<i64>,
    pub old_result: Result<i64, RuntimeError>,
    pub new_result: Result<i64, RuntimeError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvariantViolation {
    pub inputs: Vec<i64>,
    pub result: Result<i64, RuntimeError>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BehavioralDiffReport {
    pub cases_tested: usize,
    pub divergences: Vec<Divergence>,
    pub invariant_violations: Vec<InvariantViolation>,
    pub added_capabilities: Vec<String>,
    pub removed_capabilities: Vec<String>,
    pub avg_old_fuel: u64,
    pub avg_new_fuel: u64,
    pub leaked_buffers_detected: usize,
}

fn used_caps(func: &IrFunc) -> BTreeSet<String> {
    let mut caps = BTreeSet::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let Op::CallCap { cap, .. } = &inst.op {
                caps.insert(cap.clone());
            }
        }
    }
    caps
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        // Bijectively mix seed with a golden-ratio constant so seed 0 still produces rich entropy.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range_i64(&mut self, min: i64, max: i64) -> i64 {
        debug_assert!(min <= max);
        let span = (max as i128 - min as i128 + 1) as u64;
        let offset = self.next_u64() % span;
        (min as i128 + offset as i128) as i64
    }
}

fn generate_test_cases(param_tys: &[Ty], num_random_cases: usize, seed: u64) -> Vec<Vec<i64>> {
    if param_tys.is_empty() {
        return vec![Vec::new()];
    }

    let mut cases = Vec::with_capacity(8 + num_random_cases);
    let mut seen_boundary = BTreeSet::new();

    type BoundarySpec = (i64, fn(usize) -> i64);
    let boundary_specs: [BoundarySpec; 8] = [
        (0, |_| 0),
        (1, |_| 1),
        (-1, |_| 0),
        (10, |idx| (idx % 2) as i64),
        (-10, |idx| ((idx + 1) % 2) as i64),
        (42, |_| 1),
        (i64::MAX, |_| 1),
        (i64::MIN, |_| 0),
    ];

    for (i64_val, bool_fn) in boundary_specs {
        let case: Vec<i64> = param_tys
            .iter()
            .enumerate()
            .map(|(idx, ty)| match ty {
                Ty::I64 => i64_val,
                Ty::Bool => bool_fn(idx),
                _ => 0,
            })
            .collect();
        if seen_boundary.insert(case.clone()) {
            cases.push(case);
        }
    }

    let mut rng = SplitMix64::new(seed);
    for _ in 0..num_random_cases {
        let case: Vec<i64> = param_tys
            .iter()
            .map(|ty| match ty {
                Ty::Bool => (rng.next_u64() & 1) as i64,
                Ty::I64 => match rng.next_u64() & 3 {
                    0 | 1 => rng.gen_range_i64(-100, 100),
                    2 => rng.gen_range_i64(-10_000, 10_000),
                    _ => rng.next_u64() as i64,
                },
                _ => 0,
            })
            .collect();
        cases.push(case);
    }

    cases
}

pub fn run_behavioral_diff<F>(
    old_fn: &CompiledFunc,
    new_fn: &CompiledFunc,
    host: &HostBindings,
    num_random_cases: usize,
    seed: u64,
    invariant: F,
) -> BehavioralDiffReport
where
    F: Fn(&[i64], &Result<i64, RuntimeError>) -> Result<(), String>,
{
    let old_caps = used_caps(old_fn.verified().ir());
    let new_caps = used_caps(new_fn.verified().ir());
    let added_capabilities: Vec<String> = new_caps.difference(&old_caps).cloned().collect();
    let removed_capabilities: Vec<String> = old_caps.difference(&new_caps).cloned().collect();

    let param_tys: Vec<Ty> = new_fn
        .verified()
        .ir()
        .blocks
        .first()
        .map(|entry| entry.params.iter().map(|(_, ty)| *ty).collect())
        .unwrap_or_default();

    let cases = generate_test_cases(&param_tys, num_random_cases, seed);
    let cases_tested = cases.len();

    let mut divergences = Vec::new();
    let mut invariant_violations = Vec::new();
    let mut old_fuel_total: u128 = 0;
    let mut old_ok_count: u64 = 0;
    let mut new_fuel_total: u128 = 0;
    let mut new_ok_count: u64 = 0;
    let mut leaked_buffers_detected: usize = 0;

    let restore = host.snapshot();

    for inputs in cases {
        if let Some(r) = &restore {
            r();
        }
        let old_exec = old_fn.call(&inputs, host);
        if let Some(r) = &restore {
            r();
        }
        let new_exec = new_fn.call(&inputs, host);

        if let Ok(ref o) = old_exec {
            old_fuel_total += o.fuel_consumed as u128;
            old_ok_count += 1;
            if o.live_buffers_remaining > 0 {
                leaked_buffers_detected += 1;
            }
        }
        if let Ok(ref n) = new_exec {
            new_fuel_total += n.fuel_consumed as u128;
            new_ok_count += 1;
            if n.live_buffers_remaining > 0 {
                leaked_buffers_detected += 1;
            }
        }

        let old_res = old_exec.map(|o| o.return_value);
        let new_res = new_exec.map(|n| n.return_value);

        if old_res != new_res {
            divergences.push(Divergence {
                inputs: inputs.clone(),
                old_result: old_res,
                new_result: new_res.clone(),
            });
        }

        if let Err(reason) = invariant(&inputs, &new_res) {
            invariant_violations.push(InvariantViolation {
                inputs,
                result: new_res,
                reason,
            });
        }
    }

    if let Some(r) = &restore {
        r();
    }

    let avg_old_fuel = if old_ok_count > 0 {
        (old_fuel_total / old_ok_count as u128) as u64
    } else {
        0
    };
    let avg_new_fuel = if new_ok_count > 0 {
        (new_fuel_total / new_ok_count as u128) as u64
    } else {
        0
    };

    BehavioralDiffReport {
        cases_tested,
        divergences,
        invariant_violations,
        added_capabilities,
        removed_capabilities,
        avg_old_fuel,
        avg_new_fuel,
        leaked_buffers_detected,
    }
}

pub fn format_diff_summary(report: &BehavioralDiffReport) -> String {
    const MAX_EXAMPLES: usize = 5;

    let mut out = String::new();
    let _ = writeln!(out, "Behavioral Diff Summary");
    let _ = writeln!(out, "Cases tested: {}", report.cases_tested);

    if report.added_capabilities.is_empty() && report.removed_capabilities.is_empty() {
        let _ = writeln!(out, "Capabilities: unchanged");
    } else {
        let _ = writeln!(out, "Capabilities:");
        for cap in &report.added_capabilities {
            let _ = writeln!(out, "  + {cap}");
        }
        for cap in &report.removed_capabilities {
            let _ = writeln!(out, "  - {cap}");
        }
    }

    let fuel_delta = report.avg_new_fuel as i128 - report.avg_old_fuel as i128;
    let _ = writeln!(
        out,
        "Average fuel: {} -> {} ({:+})",
        report.avg_old_fuel, report.avg_new_fuel, fuel_delta
    );
    let _ = writeln!(
        out,
        "Buffer leaks detected: {}",
        report.leaked_buffers_detected
    );

    let _ = writeln!(out, "Divergences: {}", report.divergences.len());
    for div in report.divergences.iter().take(MAX_EXAMPLES) {
        let _ = writeln!(
            out,
            "  - inputs={:?} old={:?} new={:?}",
            div.inputs, div.old_result, div.new_result
        );
    }
    if report.divergences.len() > MAX_EXAMPLES {
        let _ = writeln!(
            out,
            "  ... and {} more divergences",
            report.divergences.len() - MAX_EXAMPLES
        );
    }

    let _ = writeln!(
        out,
        "Invariant violations: {}",
        report.invariant_violations.len()
    );
    for viol in report.invariant_violations.iter().take(MAX_EXAMPLES) {
        let _ = writeln!(
            out,
            "  - inputs={:?} result={:?} reason={}",
            viol.inputs, viol.result, viol.reason
        );
    }
    if report.invariant_violations.len() > MAX_EXAMPLES {
        let _ = writeln!(
            out,
            "  ... and {} more invariant violations",
            report.invariant_violations.len() - MAX_EXAMPLES
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CapSig, CapabilityManifest, Terminator};
    use crate::verify::verify;

    #[test]
    fn splitmix64_is_deterministic_and_handles_zero_seed() {
        let mut a = SplitMix64::new(0);
        let mut b = SplitMix64::new(0);
        let mut c = SplitMix64::new(1);

        let seq_a: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..16).map(|_| c.next_u64()).collect();

        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
        assert!(seq_a.iter().any(|&v| v != 0));

        let cases1 = generate_test_cases(&[Ty::I64, Ty::Bool], 20, 0);
        let cases2 = generate_test_cases(&[Ty::I64, Ty::Bool], 20, 0);
        assert_eq!(cases1, cases2);
        assert_eq!(cases1.len(), 28);
        assert!(
            cases1
                .iter()
                .all(|c| c.len() == 2 && (c[1] == 0 || c[1] == 1))
        );
    }

    #[test]
    fn zero_arity_generates_single_empty_case() {
        let cases = generate_test_cases(&[], 50, 42);
        assert_eq!(cases, vec![Vec::<i64>::new()]);
    }

    #[test]
    fn format_diff_summary_formats_report_and_truncates_examples() {
        let divergences = (0..7)
            .map(|i| Divergence {
                inputs: vec![i],
                old_result: Ok(i),
                new_result: Ok(i + 1),
            })
            .collect();
        let invariant_violations = vec![InvariantViolation {
            inputs: vec![0],
            result: Ok(1),
            reason: "must be even".to_string(),
        }];
        let report = BehavioralDiffReport {
            cases_tested: 100,
            divergences,
            invariant_violations,
            added_capabilities: vec!["audit.log".to_string()],
            removed_capabilities: vec!["legacy.trace".to_string()],
            avg_old_fuel: 12,
            avg_new_fuel: 18,
            leaked_buffers_detected: 0,
        };

        let summary = format_diff_summary(&report);
        assert!(summary.contains("Cases tested: 100"));
        assert!(summary.contains("+ audit.log"));
        assert!(summary.contains("- legacy.trace"));
        assert!(summary.contains("Average fuel: 12 -> 18 (+6)"));
        assert!(summary.contains("Buffer leaks detected: 0"));
        assert!(summary.contains("Divergences: 7"));
        assert!(summary.contains("... and 2 more divergences"));
        assert!(summary.contains("Invariant violations: 1"));
        assert!(summary.contains("reason=must be even"));
    }

    #[test]
    fn behavioral_diff_detects_capabilities_divergences_and_invariants() {
        let (mut old_ir, old_entry, old_params) = IrFunc::new("old_fn", vec![Ty::I64], Ty::I64);
        let one = old_ir
            .append_inst(old_entry, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let old_sum = old_ir
            .append_inst(old_entry, Some(Ty::I64), Op::Add(old_params[0], one))
            .unwrap();
        old_ir.set_terminator(old_entry, Terminator::Return(old_sum));

        let (mut new_ir, new_entry, new_params) = IrFunc::new("new_fn", vec![Ty::I64], Ty::I64);
        let _logged = new_ir
            .append_inst(
                new_entry,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "audit.log".to_string(),
                    args: vec![new_params[0]],
                },
            )
            .unwrap();
        let two = new_ir
            .append_inst(new_entry, Some(Ty::I64), Op::ConstI64(2))
            .unwrap();
        let new_sum = new_ir
            .append_inst(new_entry, Some(Ty::I64), Op::Add(new_params[0], two))
            .unwrap();
        new_ir.set_terminator(new_entry, Terminator::Return(new_sum));

        let mut manifest = CapabilityManifest::default();
        manifest.capabilities.insert(
            "audit.log".to_string(),
            CapSig {
                params: vec![Ty::I64],
                ret: Ty::I64,
            },
        );

        let old_verified = verify(&old_ir, &manifest).expect("old IR should verify");
        let new_verified = verify(&new_ir, &manifest).expect("new IR should verify");
        let old_compiled = CompiledFunc::compile(&old_verified).expect("old IR should compile");
        let new_compiled = CompiledFunc::compile(&new_verified).expect("new IR should compile");

        let mut host = HostBindings::new();
        host.register("audit.log", |_ctx, _args| Ok(0));

        let report = run_behavioral_diff(
            &old_compiled,
            &new_compiled,
            &host,
            20,
            12345,
            |inputs, res| {
                if inputs[0] == 0 {
                    return Err("zero input rejected by test invariant".to_string());
                }
                match res {
                    Ok(v) if *v == inputs[0].wrapping_add(2) => Ok(()),
                    _ => Err("expected x + 2".to_string()),
                }
            },
        );

        assert_eq!(report.cases_tested, 28);
        assert_eq!(report.added_capabilities, vec!["audit.log".to_string()]);
        assert!(report.removed_capabilities.is_empty());
        assert_eq!(report.leaked_buffers_detected, 0);
        assert_eq!(report.divergences.len(), report.cases_tested);
        assert!(!report.invariant_violations.is_empty());
        assert!(
            report
                .invariant_violations
                .iter()
                .any(|v| v.inputs == vec![0] && v.reason.contains("zero input"))
        );
    }
}
