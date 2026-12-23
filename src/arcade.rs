use crate::ir::{CapSig, CapabilityManifest, Ty};
use crate::jit::{CapArg, HostBindings};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

pub const SCREEN_W: usize = 320;
pub const SCREEN_H: usize = 240;
pub const RAM_SLOTS: usize = 256;
pub const MAX_PIXEL_WRITES_PER_CALL: u64 = (SCREEN_W * SCREEN_H * 16) as u64;

pub const INPUT_LEFT: i64 = 1;
pub const INPUT_RIGHT: i64 = 2;
pub const INPUT_JUMP: i64 = 4;
pub const INPUT_RESET: i64 = 8;

const AUDIT_RING_CAPACITY: usize = 1024;

#[derive(Clone, Debug)]
pub struct ArcadeState {
    pub framebuffer: Vec<u32>,
    pub ram: [i64; RAM_SLOTS],
    pub audit_ring: VecDeque<i64>,
    pub pixel_writes_this_call: u64,
}

impl Default for ArcadeState {
    fn default() -> Self {
        Self::new()
    }
}

impl ArcadeState {
    pub fn new() -> Self {
        Self {
            framebuffer: vec![0; SCREEN_W * SCREEN_H],
            ram: [0; RAM_SLOTS],
            audit_ring: VecDeque::new(),
            pixel_writes_this_call: 0,
        }
    }

    pub fn reset_call_budget(&mut self) {
        self.pixel_writes_this_call = 0;
    }

    fn push_audit(&mut self, val: i64) {
        if self.audit_ring.len() >= AUDIT_RING_CAPACITY {
            self.audit_ring.pop_front();
        }
        self.audit_ring.push_back(val);
    }
}

pub fn arcade_manifest() -> CapabilityManifest {
    let mut manifest = CapabilityManifest {
        max_fuel: 20_000,
        max_live_buffers: 64,
        ..Default::default()
    };
    manifest.capabilities.insert(
        "ram.load".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "ram.store".to_string(),
        CapSig {
            params: vec![Ty::I64, Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "gfx.clear".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "gfx.rect".to_string(),
        CapSig {
            params: vec![Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "vault.accumulate".to_string(),
        CapSig {
            params: vec![Ty::RefMutBuf, Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "vault.inspect".to_string(),
        CapSig {
            params: vec![Ty::RefBuf],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "log.i64".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest.capabilities.insert(
        "audit.record".to_string(),
        CapSig {
            params: vec![Ty::I64],
            ret: Ty::I64,
        },
    );
    manifest
}

pub fn arcade_host(state: Arc<Mutex<ArcadeState>>) -> HostBindings {
    let mut host = HostBindings::new();

    {
        let state = Arc::clone(&state);
        host.set_on_call_start(move || {
            let mut guard = match state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.reset_call_budget();
        });
    }

    {
        let state = Arc::clone(&state);
        host.set_snapshot_hook(move || {
            let saved = match state.lock() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            let state = Arc::clone(&state);
            Box::new(move || {
                let mut guard = match state.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                *guard = saved.clone();
            })
        });
    }

    {
        let state = Arc::clone(&state);
        host.register("ram.load", move |_ctx, args| {
            let CapArg::I64(addr) = args[0] else {
                return Err("ram.load expects I64 address".to_string());
            };
            if addr < 0 || addr >= RAM_SLOTS as i64 {
                return Err(format!(
                    "ram.load address {addr} out of bounds 0..{RAM_SLOTS}"
                ));
            }
            let guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            Ok(guard.ram[addr as usize])
        });
    }

    {
        let state = Arc::clone(&state);
        host.register("ram.store", move |_ctx, args| {
            let CapArg::I64(addr) = args[0] else {
                return Err("ram.store expects I64 address".to_string());
            };
            let CapArg::I64(val) = args[1] else {
                return Err("ram.store expects I64 value".to_string());
            };
            if addr < 0 || addr >= RAM_SLOTS as i64 {
                return Err(format!(
                    "ram.store address {addr} out of bounds 0..{RAM_SLOTS}"
                ));
            }
            let mut guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            guard.ram[addr as usize] = val;
            Ok(val)
        });
    }

    {
        let state = Arc::clone(&state);
        host.register("gfx.clear", move |_ctx, args| {
            let CapArg::I64(rgb) = args[0] else {
                return Err("gfx.clear expects I64 color".to_string());
            };
            let mut guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            let pixels = (SCREEN_W * SCREEN_H) as u64;
            let next_writes = guard.pixel_writes_this_call.saturating_add(pixels);
            if next_writes > MAX_PIXEL_WRITES_PER_CALL {
                return Err("per-call pixel write budget exceeded".to_string());
            }
            guard.pixel_writes_this_call = next_writes;
            let color = (rgb as u32) & 0x00FF_FFFF;
            guard.framebuffer.fill(color);
            Ok(0)
        });
    }

    {
        let state = Arc::clone(&state);
        host.register("gfx.rect", move |_ctx, args| {
            let CapArg::I64(x) = args[0] else {
                return Err("gfx.rect expects I64 x".to_string());
            };
            let CapArg::I64(y) = args[1] else {
                return Err("gfx.rect expects I64 y".to_string());
            };
            let CapArg::I64(w) = args[2] else {
                return Err("gfx.rect expects I64 w".to_string());
            };
            let CapArg::I64(h) = args[3] else {
                return Err("gfx.rect expects I64 h".to_string());
            };
            let CapArg::I64(rgb) = args[4] else {
                return Err("gfx.rect expects I64 color".to_string());
            };
            if w <= 0 || h <= 0 {
                return Ok(0);
            }
            let x0 = x.clamp(0, SCREEN_W as i64) as usize;
            let x1 = x.saturating_add(w).clamp(0, SCREEN_W as i64) as usize;
            let y0 = y.clamp(0, SCREEN_H as i64) as usize;
            let y1 = y.saturating_add(h).clamp(0, SCREEN_H as i64) as usize;
            if x0 >= x1 || y0 >= y1 {
                return Ok(0);
            }
            let area = ((x1 - x0) * (y1 - y0)) as u64;
            let mut guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            let next_writes = guard.pixel_writes_this_call.saturating_add(area);
            if next_writes > MAX_PIXEL_WRITES_PER_CALL {
                return Err("per-call pixel write budget exceeded".to_string());
            }
            guard.pixel_writes_this_call = next_writes;
            let color = (rgb as u32) & 0x00FF_FFFF;
            for row in y0..y1 {
                let row_start = row * SCREEN_W;
                guard.framebuffer[row_start + x0..row_start + x1].fill(color);
            }
            Ok(area as i64)
        });
    }

    host.register("vault.accumulate", |ctx, args| {
        let CapArg::RefMutBuf(idx) = args[0] else {
            return Err("vault.accumulate expects RefMutBuf as arg 0".to_string());
        };
        let CapArg::I64(delta) = args[1] else {
            return Err("vault.accumulate expects I64 as arg 1".to_string());
        };
        let cur = ctx.read_buf(idx)?;
        let next = cur.saturating_add(delta);
        ctx.write_buf(idx, next)?;
        Ok(next)
    });

    host.register("vault.inspect", |ctx, args| {
        let CapArg::RefBuf(idx) = args[0] else {
            return Err("vault.inspect expects RefBuf as arg 0".to_string());
        };
        ctx.read_buf(idx)
    });

    {
        let state = Arc::clone(&state);
        host.register("log.i64", move |_ctx, args| {
            let CapArg::I64(val) = args[0] else {
                return Err("log.i64 expects I64".to_string());
            };
            let mut guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            guard.push_audit(val);
            Ok(val)
        });
    }

    {
        let state = Arc::clone(&state);
        host.register("audit.record", move |_ctx, args| {
            let CapArg::I64(val) = args[0] else {
                return Err("audit.record expects I64".to_string());
            };
            let mut guard = state
                .lock()
                .map_err(|_| "arcade state mutex poisoned".to_string())?;
            guard.push_audit(val);
            Ok(val)
        });
    }

    host
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RuntimeError;
    use crate::diff::run_behavioral_diff;
    use crate::ir::{IrFunc, Op, Terminator, Ty};
    use crate::jit::CompiledFunc;
    use crate::verify::verify;

    #[test]
    fn ram_load_and_store_enforce_bounds() {
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        let host = arcade_host(Arc::clone(&state));
        let manifest = arcade_manifest();

        // Write addr -> val, then read back addr.
        let (mut f, bb0, params) = IrFunc::new("ram_rw", vec![Ty::I64, Ty::I64], Ty::I64);
        let addr = params[0];
        let val = params[1];
        let _ = f
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "ram.store".to_string(),
                    args: vec![addr, val],
                },
            )
            .unwrap();
        let loaded = f
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "ram.load".to_string(),
                    args: vec![addr],
                },
            )
            .unwrap();
        f.set_terminator(bb0, Terminator::Return(loaded));

        let verified = verify(&f, &manifest).expect("verify failed");
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");

        let ok = compiled.call(&[0, 123], &host).expect("addr 0 must work");
        assert_eq!(ok.return_value, 123);

        let ok_last = compiled
            .call(&[(RAM_SLOTS - 1) as i64, -999], &host)
            .expect("last slot must work");
        assert_eq!(ok_last.return_value, -999);

        for bad_addr in [-1, RAM_SLOTS as i64, i64::MIN, i64::MAX] {
            let err = compiled
                .call(&[bad_addr, 7], &host)
                .expect_err("out-of-bounds address must trap");
            assert!(
                matches!(err, RuntimeError::CapabilityFailed { ref cap, .. } if cap == "ram.store"),
                "expected CapabilityFailed for ram.store on {bad_addr}, got {err:?}"
            );
        }

        // Also check ram.load out-of-bounds directly.
        let (mut fload, bb0, params) = IrFunc::new("ram_r", vec![Ty::I64], Ty::I64);
        let loaded = fload
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "ram.load".to_string(),
                    args: vec![params[0]],
                },
            )
            .unwrap();
        fload.set_terminator(bb0, Terminator::Return(loaded));
        let vload = verify(&fload, &manifest).expect("verify failed");
        let cload = CompiledFunc::compile(&vload).expect("compile failed");
        for bad_addr in [-1, RAM_SLOTS as i64, i64::MAX] {
            let err = cload
                .call(&[bad_addr], &host)
                .expect_err("out-of-bounds ram.load must trap");
            assert!(
                matches!(err, RuntimeError::CapabilityFailed { ref cap, .. } if cap == "ram.load"),
                "expected CapabilityFailed for ram.load on {bad_addr}, got {err:?}"
            );
        }
    }

    #[test]
    fn gfx_rect_clips_negative_and_overflowing_coordinates() {
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        let host = arcade_host(Arc::clone(&state));
        let manifest = arcade_manifest();

        let (mut f, bb0, params) = IrFunc::new(
            "draw_rect",
            vec![Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I64],
            Ty::I64,
        );
        let area = f
            .append_inst(
                bb0,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "gfx.rect".to_string(),
                    args: params,
                },
            )
            .unwrap();
        f.set_terminator(bb0, Terminator::Return(area));

        let verified = verify(&f, &manifest).expect("verify failed");
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");

        // Partially offscreen top-left: (-5, -3, 10, 8) -> visible [0..5) x [0..5) = 25 pixels.
        let r1 = compiled
            .call(&[-5, -3, 10, 8, 0xFF11_2233], &host)
            .expect("clipped rect must succeed");
        assert_eq!(r1.return_value, 25);
        {
            let guard = state.lock().expect("lock");
            assert_eq!(guard.framebuffer[0], 0x0011_2233);
            assert_eq!(guard.framebuffer[4 * SCREEN_W + 4], 0x0011_2233);
            assert_eq!(guard.framebuffer[5], 0);
        }

        // Saturating overflow on x + w and y + h: (310, 230, i64::MAX, i64::MAX) -> 10 x 10 = 100.
        let r2 = compiled
            .call(&[310, 230, i64::MAX, i64::MAX, 0x00AA_BBCC], &host)
            .expect("overflowing rect must clip safely");
        assert_eq!(r2.return_value, 100);

        // Zero / negative dimensions draw 0 pixels.
        assert_eq!(
            compiled
                .call(&[0, 0, 0, 10, 0xFFFFFF], &host)
                .unwrap()
                .return_value,
            0
        );
        assert_eq!(
            compiled
                .call(&[0, 0, 10, -5, 0xFFFFFF], &host)
                .unwrap()
                .return_value,
            0
        );

        // Completely offscreen negative coordinates draw 0 pixels.
        assert_eq!(
            compiled
                .call(&[i64::MIN, i64::MIN, 50, 50, 0xFFFFFF], &host)
                .unwrap()
                .return_value,
            0
        );
    }

    #[test]
    fn pixel_write_budget_enforced_and_reset_between_calls() {
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        let host = arcade_host(Arc::clone(&state));
        let manifest = arcade_manifest();

        // Loop calling gfx.clear(0) `n` times.
        let (mut f, bb0, params) = IrFunc::new("clear_n", vec![Ty::I64], Ty::I64);
        let n = params[0];
        let zero = f.append_inst(bb0, Some(Ty::I64), Op::ConstI64(0)).unwrap();
        let (bb_loop, loop_params) = f.add_block(vec![Ty::I64]);
        let (bb_body, _) = f.add_block(vec![]);
        let (bb_exit, _) = f.add_block(vec![]);

        f.set_terminator(
            bb0,
            Terminator::Jump {
                target: bb_loop,
                args: vec![zero],
            },
        );
        let i = loop_params[0];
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
        let color = f
            .append_inst(bb_body, Some(Ty::I64), Op::ConstI64(0x123456))
            .unwrap();
        let _ = f
            .append_inst(
                bb_body,
                Some(Ty::I64),
                Op::CallCap {
                    cap: "gfx.clear".to_string(),
                    args: vec![color],
                },
            )
            .unwrap();
        let one = f
            .append_inst(bb_body, Some(Ty::I64), Op::ConstI64(1))
            .unwrap();
        let next_i = f
            .append_inst(bb_body, Some(Ty::I64), Op::Add(i, one))
            .unwrap();
        f.set_terminator(
            bb_body,
            Terminator::Jump {
                target: bb_loop,
                args: vec![next_i],
            },
        );
        f.set_terminator(bb_exit, Terminator::Return(i));

        let verified = verify(&f, &manifest).expect("verify failed");
        let compiled = CompiledFunc::compile(&verified).expect("compile failed");

        // Exactly 16 clears == MAX_PIXEL_WRITES_PER_CALL -> succeeds.
        let ok1 = compiled
            .call(&[16], &host)
            .expect("16 clears must fit budget");
        assert_eq!(ok1.return_value, 16);

        // Calling 16 clears again must also succeed because on_call_start resets the budget.
        let ok2 = compiled
            .call(&[16], &host)
            .expect("second call must reset pixel write budget");
        assert_eq!(ok2.return_value, 16);

        // 17 clears exceeds MAX_PIXEL_WRITES_PER_CALL -> traps with CapabilityFailed.
        let err = compiled
            .call(&[17], &host)
            .expect_err("17 clears must exceed pixel write budget");
        assert!(
            matches!(err, RuntimeError::CapabilityFailed { ref cap, .. } if cap == "gfx.clear"),
            "expected CapabilityFailed on gfx.clear, got {err:?}"
        );
    }

    #[test]
    fn behavioral_diff_isolates_ram_mutations_via_snapshot_hook() {
        let state = Arc::new(Mutex::new(ArcadeState::new()));
        {
            let mut guard = state.lock().expect("lock");
            guard.ram[0] = 100;
        }
        let host = arcade_host(Arc::clone(&state));
        let manifest = arcade_manifest();

        // Both v1 and v2 read ram[0], add input x, store back to ram[0], and return the new value.
        // Without snapshot isolation, v2 would observe v1's mutated ram[0] and report a false divergence!
        let build_inc = |name: &str| {
            let (mut f, bb0, params) = IrFunc::new(name, vec![Ty::I64], Ty::I64);
            let x = params[0];
            let zero = f.append_inst(bb0, Some(Ty::I64), Op::ConstI64(0)).unwrap();
            let cur = f
                .append_inst(
                    bb0,
                    Some(Ty::I64),
                    Op::CallCap {
                        cap: "ram.load".to_string(),
                        args: vec![zero],
                    },
                )
                .unwrap();
            let next = f.append_inst(bb0, Some(Ty::I64), Op::Add(cur, x)).unwrap();
            let stored = f
                .append_inst(
                    bb0,
                    Some(Ty::I64),
                    Op::CallCap {
                        cap: "ram.store".to_string(),
                        args: vec![zero, next],
                    },
                )
                .unwrap();
            f.set_terminator(bb0, Terminator::Return(stored));
            f
        };

        let v1 = verify(&build_inc("inc_v1"), &manifest).expect("v1 verify");
        let v2 = verify(&build_inc("inc_v2"), &manifest).expect("v2 verify");
        let c1 = CompiledFunc::compile(&v1).expect("v1 compile");
        let c2 = CompiledFunc::compile(&v2).expect("v2 compile");

        let report = run_behavioral_diff(&c1, &c2, &host, 16, 42, |_, _| Ok(()));
        assert_eq!(
            report.divergences.len(),
            0,
            "identical stateful functions must not diverge when snapshot hook isolates state"
        );
        assert_eq!(report.leaked_buffers_detected, 0);

        // Host RAM must be restored to its pre-diff value (100).
        let guard = state.lock().expect("lock");
        assert_eq!(guard.ram[0], 100);
    }
}
