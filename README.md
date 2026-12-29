# Agent-Native Compiler

**A compiler with no text source files — agents mutate a typed SSA/CFG IR graph directly into verified native code.**

[Get started](#get-started) · [Architecture](#architecture) · [Examples](#examples) · [MCP](#connect-an-llm-via-mcp) · [Repository](#repository)

> [!WARNING]
> **Agent-Native Compiler is an early R&D proof of concept (`v0.1.0`).** The IR surface, verification rules, and AOT runtime are experimental and will change without backward compatibility. **Do not use in production.**

Agent-Native Compiler eliminates layers designed purely for human text editing (source files, syntax, lexers, parsers, ASTs) while preserving Rust-style memory safety, capability sandboxing, and deterministic native code generation via Cranelift (`aarch64` / `x86_64`).

* **No source files, no parser.** AI agents build and mutate an arena-based SSA/CFG IR graph directly via MCP or JSON-RPC — zero tokens spent on syntax, formatting, or imports.
* **Memory safety without GC.** A 6-gate MIR/Polonius-style verifier checks SSA dominance, ownership, move semantics, and NLL borrow intervals (`&Buf` / `&mut Buf`) in microseconds, then synthesizes deterministic LIFO `Drop` instructions automatically.
* **Zero `unsafe`, host-enforced sandbox.** No raw pointers or ambient syscalls. External I/O runs strictly through a host-owned `CapabilityManifest` with per-block fuel metering and live-buffer caps.
* **Shared JIT & AOT native backend.** A single Cranelift lowering pass targets both in-memory execution (`cranelift-jit`) and standalone native executables (`cranelift-object` + C runtime shim).
* **Deterministic human review.** Instead of reading syntax diffs or prose docs that drift, humans inspect read-only projections rendered directly from verified IR (pseudocode / Graphviz DOT) and property-fuzzed behavioral diffs.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/architecture.svg">
  <img alt="Agent-Native Compiler Architecture" src="docs/architecture.svg">
</picture>

| Layer | Traditional Toolchain | Agent-Native Compiler |
|---|---|---|
| **Source of truth** | Text files (`.rs`, `.go`, `.ts`) | **Typed SSA/CFG IR graph** (`IrFunc`) |
| **Frontend** | Lexer, parser, AST | **Eliminated** — mutated directly via API / MCP |
| **Safety** | File-level borrow/type check | **6-gate verifier** → crate-sealed `VerifiedFunc` |
| **Codegen** | LLVM / Cranelift | **Cranelift 0.139** (shared JIT + AOT lowering) |
| **Review & docs** | Text diffs & `.md` files | **Deterministic IR projection** + **Behavioral Diff** |

## Get started

Install from a local clone or directly from GitHub:

```sh
cargo install --path .
# or:
cargo install --git https://github.com/Open-Makers/agent-native-compiler
```

Run the 5-stage end-to-end walkthrough (graph construction → ownership error → self-repair → JIT execution → behavioral diff):

```sh
cargo run
```

Or connect your coding agent via MCP (GitHub Copilot CLI):

```sh
copilot mcp add agent-native-compiler -- agent-native-compiler --mcp
```

| Platform | Needs |
|---|---|
| macOS (Apple Silicon / x86-64) | Rust (edition 2024), Xcode Command Line Tools (`cc`, AppKit/CoreGraphics for AOT window) |
| Linux (x86-64 / arm64) | Rust (edition 2024), `cc` (for AOT linking) |
| Headless / CI builds | Works without GUI dependencies via `--no-default-features` |

## Examples

### Build, verify, and JIT-execute IR over JSON-RPC

Construct `add1(x) = x + 1` directly as SSA instructions without writing source text:

```sh
printf '%s\n' \
  '{"action":"begin_function","name":"add1","params":["I64"],"ret_ty":"I64"}' \
  '{"action":"append_inst","block":0,"result_ty":"I64","op":{"ConstI64":1}}' \
  '{"action":"append_inst","block":0,"result_ty":"I64","op":{"Add":[0,1]}}' \
  '{"action":"set_terminator","block":0,"terminator":{"Return":2}}' \
  '{"action":"commit"}' \
  '{"action":"execute","args":[41]}' \
  | cargo run --quiet -- --json-rpc
```

### Run the pure-IR Mario platformer (JIT)

[`examples/mario.ir.json`](examples/mario.ir.json) is a playable 320×240 60 FPS platformer stored solely as a verified `IrFunc` graph (`mario_frame(tick, input) -> score`) with **zero game logic in `.rs` files**. Every frame exercises `ram.load`/`ram.store`, `gfx.clear`/`gfx.rect`, and an `OwnedBuf` lifecycle (`AllocBuf` → `BorrowMut` → `BorrowShared` → auto-`Drop`).

```sh
cargo run --release -- --run-window examples/mario.ir.json
```

Controls: `←`/`→` or `A`/`D` move · `Space`/`↑`/`W` jump · `R` restart · `Esc` quit.

### Compile to a standalone native binary (AOT)

Compile the same IR graph ahead-of-time into a standalone executable with zero Rust/Cargo runtime dependency:

```sh
cargo run --release -- --build examples/mario.ir.json -o ./mario
./mario
```

Run any AOT arcade binary headlessly for deterministic verification (emits JSON with a 64-bit FNV-1a framebuffer hash):

```sh
ANC_HEADLESS_FRAMES=180 ANC_HEADLESS_INPUT=6 ./mario
```

### Render deterministic projections

Inspect verified IR as anti-spoofing pseudocode or a Graphviz DOT control-flow graph:

```sh
cargo run --release -- --project-file examples/mario.ir.json
cargo run -- --dot
```

## Connect an LLM via MCP

Add to `.mcp.json` (GitHub Copilot CLI, Claude Code, Cursor, or Orca). Pass `--arcade` alongside `--mcp` to bind the 320×240 arcade capability host.

```json
{
  "mcpServers": {
    "agent-native-compiler": {
      "command": "agent-native-compiler",
      "args": ["--mcp"]
    }
  }
}
```

| Tool | Purpose |
|---|---|
| `get_manifest` | Inspect host-granted capability signatures, fuel, and buffer limits (`set_manifest` is intentionally withheld) |
| `begin_function`, `add_block`, `append_inst`, `set_terminator`, `load_ir` | Mutate or replace the draft SSA/CFG IR graph directly |
| `commit` | Run the 6-gate verifier, elaborate `Drop`s, and JIT-compile via Cranelift |
| `execute` | Run the active compiled revision with fuel metering and capability enforcement |
| `project`, `export_ir` | Render deterministic pseudocode/DOT or export raw `IrFunc` JSON |
| `behavioral_diff` | Compare previous vs. active revisions over boundary + randomized inputs |

## Repository

| Path | Contents |
|---|---|
| [`src/ir.rs`](src/ir.rs) | Typed SSA/CFG IR arenas (`IrFunc`, `BasicBlock`, `Op`, `Terminator`) and `CapabilityManifest` |
| [`src/verify.rs`](src/verify.rs) | 6-gate verifier: CFG, dominators, types, ownership, NLL borrow intervals, auto-drop elaboration |
| [`src/jit.rs`](src/jit.rs) | Shared Cranelift lowering (`lower_verified_into_module`), `cranelift-jit` backend, fuel & capability sandbox |
| [`src/aot.rs`](src/aot.rs) | `cranelift-object` codegen, `anc_config.h` generator, and native `cc` linker driver |
| [`src/aot_runtime.c`](src/aot_runtime.c) | Embedded C/Objective-C runtime shim (`__anc_*` sandbox helpers, headless runner, macOS AppKit window) |
| [`src/projection.rs`](src/projection.rs) | Deterministic read-only pseudocode and Graphviz DOT renderers |
| [`src/diff.rs`](src/diff.rs) | Boundary + deterministic PRNG behavioral diffing across revisions |
| [`src/api.rs`](src/api.rs) / [`src/mcp.rs`](src/mcp.rs) | Stateful JSON-RPC agent API and zero-dependency MCP stdio server |
| [`src/arcade.rs`](src/arcade.rs) | 320×240 framebuffer, 256-slot RAM, and vault capability host for arcade IR |
| [`examples/mario.ir.json`](examples/mario.ir.json) | Pure serialized `IrFunc` graph for the playable Mario-style platformer |
| [`tests/`](tests/) | `proptest` soundness & oracle suite (`poc_e2e.rs`), MCP tests (`mcp_e2e.rs`), JIT/AOT parity (`mario_e2e.rs`) |

### Tests & Lints

```sh
cargo test
cargo clippy --all-targets -- -D warnings
```

## License

MIT — see [LICENSE](LICENSE).


