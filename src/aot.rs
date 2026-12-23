use crate::arcade::{MAX_PIXEL_WRITES_PER_CALL, RAM_SLOTS, SCREEN_H, SCREEN_W, arcade_manifest};
use crate::ir::{CapSig, Ty};
use crate::jit::lower_verified_into_module;
use crate::{RuntimeError, VerifiedFunc};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_object::{ObjectBuilder, ObjectModule};
use std::fmt::Write as _;
use std::fs::{self, DirBuilder};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};

const AOT_RUNTIME_C: &str = include_str!("aot_runtime.c");
static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempBuildDir {
    path: PathBuf,
}

impl TempBuildDir {
    fn create() -> io::Result<Self> {
        let base = std::env::temp_dir();
        let pid = process::id();
        for _ in 0..1024 {
            let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("anc-aot-{pid}-{seq}"));
            let mut builder = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary build directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempBuildDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn validate_aot_verified(verified: &VerifiedFunc) -> Result<(), RuntimeError> {
    let ir = verified.ir();
    let entry_params = &ir.blocks[0].params;
    if entry_params.len() != 2
        || entry_params[0].1 != Ty::I64
        || entry_params[1].1 != Ty::I64
        || ir.ret_ty != Ty::I64
    {
        return Err(RuntimeError::CompileError(format!(
            "standalone arcade executables require entry signature `(tick: I64, input: I64) -> I64`, got `{:?} -> {:?}`",
            entry_params.iter().map(|(_, ty)| *ty).collect::<Vec<_>>(),
            ir.ret_ty
        )));
    }

    let arcade = arcade_manifest();
    for (cap_name, sig) in &verified.manifest().capabilities {
        match arcade.capabilities.get(cap_name) {
            Some(expected_sig) if expected_sig == sig => {}
            Some(expected_sig) => {
                return Err(RuntimeError::CompileError(format!(
                    "capability `{cap_name}` signature mismatch for AOT arcade runtime: expected {expected_sig:?}, got {sig:?}"
                )));
            }
            None => {
                return Err(RuntimeError::CompileError(format!(
                    "unsupported capability `{cap_name}` for AOT arcade runtime"
                )));
            }
        }
    }

    Ok(())
}

pub fn emit_object_bytes(verified: &VerifiedFunc) -> Result<Vec<u8>, RuntimeError> {
    validate_aot_verified(verified)?;

    let mut flag_builder = settings::builder();
    if !cfg!(windows) {
        flag_builder.set("is_pic", "true").map_err(|e| {
            RuntimeError::CompileError(format!("failed to enable PIC codegen flag: {e}"))
        })?;
    }

    let isa_builder = cranelift_native::builder().map_err(|msg| {
        RuntimeError::CompileError(format!("host ISA is not supported by Cranelift: {msg}"))
    })?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| RuntimeError::CompileError(format!("failed to construct host ISA: {e}")))?;

    let obj_builder = ObjectBuilder::new(
        isa,
        verified.ir().name.clone(),
        cranelift_module::default_libcall_names(),
    )
    .map_err(|e| RuntimeError::CompileError(format!("failed to create ObjectBuilder: {e}")))?;
    let mut module = ObjectModule::new(obj_builder);

    let _ = lower_verified_into_module(&mut module, verified)?;

    let product = module.finish();
    product
        .emit()
        .map_err(|e| RuntimeError::CompileError(format!("failed to emit native object bytes: {e}")))
}

fn c_escape_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for &byte in input.as_bytes() {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'?' => out.push_str("\\?"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => {
                // Always emit fixed-width 3-digit octal escapes so a subsequent
                // hex character ('0'-'9', 'a'-'f', 'A'-'F') is never absorbed.
                let _ = write!(out, "\\{byte:03o}");
            }
        }
    }
    out.push('"');
    out
}

fn cap_kind_macro(name: &str) -> Result<&'static str, String> {
    match name {
        "audit.record" => Ok("ANC_CAP_AUDIT_RECORD"),
        "gfx.clear" => Ok("ANC_CAP_GFX_CLEAR"),
        "gfx.rect" => Ok("ANC_CAP_GFX_RECT"),
        "log.i64" => Ok("ANC_CAP_LOG_I64"),
        "ram.load" => Ok("ANC_CAP_RAM_LOAD"),
        "ram.store" => Ok("ANC_CAP_RAM_STORE"),
        "vault.accumulate" => Ok("ANC_CAP_VAULT_ACCUMULATE"),
        "vault.inspect" => Ok("ANC_CAP_VAULT_INSPECT"),
        other => Err(format!("unsupported capability `{other}` for AOT runtime")),
    }
}

fn cap_ty_macro(ty: Ty) -> Result<&'static str, String> {
    match ty {
        Ty::I64 => Ok("ANC_TY_I64"),
        Ty::Bool => Ok("ANC_TY_BOOL"),
        Ty::RefBuf => Ok("ANC_TY_REF_BUF"),
        Ty::RefMutBuf => Ok("ANC_TY_REF_MUT_BUF"),
        Ty::OwnedBuf => Err("OwnedBuf is not a valid capability parameter/return type".to_string()),
    }
}

fn generate_config_header(verified: &VerifiedFunc) -> Result<String, String> {
    let manifest = verified.manifest();
    let cap_entries: Vec<(&String, &CapSig)> = manifest.capabilities.iter().collect();
    let title = format!("Agent-Native Compiler - {}", verified.ir().name);

    let mut header = String::new();
    let _ = writeln!(header, "#ifndef ANC_CONFIG_H");
    let _ = writeln!(header, "#define ANC_CONFIG_H");
    let _ = writeln!(header, "#define ANC_MAX_FUEL {}ULL", manifest.max_fuel);
    let _ = writeln!(
        header,
        "#define ANC_MAX_LIVE_BUFFERS {}ULL",
        manifest.max_live_buffers
    );
    let _ = writeln!(
        header,
        "#define ANC_MAX_PIXEL_WRITES {}ULL",
        MAX_PIXEL_WRITES_PER_CALL
    );
    let _ = writeln!(header, "#define ANC_SCREEN_W {SCREEN_W}");
    let _ = writeln!(header, "#define ANC_SCREEN_H {SCREEN_H}");
    let _ = writeln!(header, "#define ANC_RAM_SLOTS {RAM_SLOTS}");
    let _ = writeln!(
        header,
        "#define ANC_WINDOW_TITLE {}",
        c_escape_string(&title)
    );
    let _ = writeln!(header, "#define ANC_CAP_COUNT {}", cap_entries.len());

    let table_len = cap_entries.len().max(1);
    let _ = writeln!(
        header,
        "static const AncCapDesc anc_cap_table[{table_len}] = {{"
    );
    if cap_entries.is_empty() {
        let _ = writeln!(header, "    {{ ANC_CAP_LOG_I64, 0, {{ 0 }}, ANC_TY_I64 }}");
    } else {
        for (cap_name, sig) in cap_entries {
            if sig.params.len() > 8 {
                return Err(format!(
                    "capability `{cap_name}` exceeds maximum supported AOT argument count of 8"
                ));
            }
            let kind = cap_kind_macro(cap_name)?;
            let ret_ty = cap_ty_macro(sig.ret)?;
            let mut param_list = Vec::with_capacity(sig.params.len().max(1));
            if sig.params.is_empty() {
                param_list.push("0");
            } else {
                for &param_ty in &sig.params {
                    param_list.push(cap_ty_macro(param_ty)?);
                }
            }
            let _ = writeln!(
                header,
                "    {{ {kind}, {}, {{ {} }}, {ret_ty} }},",
                sig.params.len(),
                param_list.join(", ")
            );
        }
    }
    let _ = writeln!(header, "}};");
    let _ = writeln!(header, "#endif");

    Ok(header)
}

fn sanitize_output_path_for_cc(output_path: &Path) -> Result<PathBuf, String> {
    if output_path.as_os_str().is_empty() {
        return Err("output path must not be empty".to_string());
    }
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        return Err(format!(
            "output directory '{}' does not exist",
            parent.display()
        ));
    }

    if output_path.is_relative() {
        let raw = output_path.to_string_lossy();
        if raw.starts_with('-') || raw.starts_with('@') {
            return Ok(Path::new(".").join(output_path));
        }
    }
    Ok(output_path.to_path_buf())
}

pub fn build_arcade_executable(verified: &VerifiedFunc, output_path: &Path) -> Result<(), String> {
    let obj_bytes =
        emit_object_bytes(verified).map_err(|e| format!("AOT compilation failed: {e:?}"))?;
    let safe_output_path = sanitize_output_path_for_cc(output_path)?;
    let config_header = generate_config_header(verified)?;

    let temp_dir = TempBuildDir::create()
        .map_err(|e| format!("failed to create temporary AOT build directory: {e}"))?;

    let obj_path = temp_dir.path().join("program.o");
    let header_path = temp_dir.path().join("anc_config.h");
    let runtime_path = temp_dir.path().join("aot_runtime.c");

    fs::write(&obj_path, &obj_bytes)
        .map_err(|e| format!("failed to write temporary object file: {e}"))?;
    fs::write(&header_path, config_header)
        .map_err(|e| format!("failed to write temporary config header: {e}"))?;
    fs::write(&runtime_path, AOT_RUNTIME_C)
        .map_err(|e| format!("failed to write temporary runtime source: {e}"))?;

    let cc_bin = std::env::var_os("ANC_CC").unwrap_or_else(|| "cc".into());
    let mut cmd = Command::new(&cc_bin);

    #[cfg(target_os = "macos")]
    {
        cmd.arg("-O2")
            .arg("-fwrapv")
            .arg("-I")
            .arg(temp_dir.path())
            .arg("-x")
            .arg("objective-c")
            .arg(&runtime_path)
            .arg("-x")
            .arg("none")
            .arg(&obj_path)
            .arg("-Wl,-w")
            .arg("-framework")
            .arg("AppKit")
            .arg("-framework")
            .arg("CoreGraphics")
            .arg("-o")
            .arg(&safe_output_path);
    }

    #[cfg(not(target_os = "macos"))]
    {
        cmd.arg("-O2")
            .arg("-fwrapv")
            .arg("-std=c11")
            .arg("-I")
            .arg(temp_dir.path())
            .arg("-x")
            .arg("c")
            .arg(&runtime_path)
            .arg("-x")
            .arg("none")
            .arg(&obj_path)
            .arg("-o")
            .arg(&safe_output_path);
    }

    let output = cmd.output().map_err(|e| {
        format!(
            "failed to invoke C compiler/linker `{}`: {e}",
            cc_bin.to_string_lossy()
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "native link failed (exit status {:?}):\nstdout: {}\nstderr: {}",
            output.status.code(),
            stdout.trim(),
            stderr.trim()
        ));
    }

    Ok(())
}
