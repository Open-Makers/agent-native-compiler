# Agent-Native Compiler

An R&D project exploring software architecture for the AI era by **eliminating abstraction layers designed purely for humans** (text source files, syntax, formatting, parsers) while preserving strict memory safety, deterministic machine-code generation, and verifiable human control.

---

## 1. Problem & Core Thesis

The traditional software toolchain (`source files (.rs/.ts/.go)` → `lexer/parser` → `AST` → `IR` → `machine code`) exists because humans read and edit text line by line. For an AI agent, text source files are an artificial bottleneck that burns tokens on syntax, punctuation, imports, and formatting.

At the same time, having an AI emit raw binaries paired with `.md` descriptions fails in practice due to:
- **Source-of-truth drift** — prose `.md` files inevitably diverge from what the binary actually executes.
- **Loss of portability and deterministic optimization** — register allocation, instruction selection, and SIMD vectorization across `x86_64` / `ARM64` are graph-coloring problems best solved by deterministic compiler backends, not probabilistic models.
- **Zero auditability** — humans cannot meaningfully review or diff raw byte streams.

**Core Thesis:** The source of truth should be neither human-oriented text files nor opaque binaries, but a **strongly typed Intermediate Representation (IR) graph** mutated directly by AI agents over a structured API, gated by Rust-style ownership/borrow verification, and compiled on the fly (JIT/AOT) by a deterministic backend.

---

## 2. What Gets Cut vs. What Stays

| Layer | Traditional Toolchain | Agent-Native Compiler |
|---|---|---|
| **Text source files** | Primary artifact (`.rs`, `.go`, `.ts`) | **Eliminated** — no syntax, formatting, style linters, or file-based imports |
| **Compiler frontend (lexer, parser, AST)** | Re-parses text on every build | **Eliminated** — the agent mutates typed IR graph nodes directly via API |
| **Source of Truth** | File tree in Git | **Typed IR Graph** (structurally versioned nodes and edges) |
| **Memory & type safety** | Checked during file compilation | **MIR / Polonius-style verifier** running in microseconds per graph mutation |
| **Backend & machine code** | Compiler backend (LLVM / Cranelift) | **Kept (Cranelift for JIT, LLVM for AOT)** — deterministic optimization and native codegen |
| **Documentation / code inspection** | Handwritten comments & `.md` files | **Deterministic Read-Only Projection** rendered on demand directly from the IR graph |

---

## 3. System Architecture

```text
                        HUMAN LAYER (Intent & Control)
  ┌─────────────────────────┐   ┌──────────────────────────┐   ┌─────────────────────────┐
  │ 1. Intent & Contracts   │   │ 2. Capability Manifest   │   │ 3. Review: Read-Only    │
  │    (invariants + tests) │   │    (net, FS, RAM/CPU)    │   │    Projection + Diff    │
  └────────────┬────────────┘   └────────────┬─────────────┘   └────────────▲────────────┘
               │                             │                              │
               ▼                             │                     (deterministic render
      ┌─────────────────┐                    │                      directly from IR)
      │    AI AGENT     │◄──────────────┐    │                              │
      └────────┬────────┘               │    │                              │
               │ (API mutations,        │    │                              │
               │  zero source files,    │    │                              │
               │  zero text syntax)     │    │                              │
               ▼                        │    │                              │
  ┌─────────────────────────────────┐   │    │                              │
  │     STRONGLY TYPED IR GRAPH     │───┼────┼──────────────────────────────┘
  │   (Source of Truth: CFG blocks, │   │    │
  │    SSA nodes, types, ownership) │   │    │
  └────────────────┬────────────────┘   │    │
                   │                    │    │
                   ▼                    │    │
  ┌─────────────────────────────────┐   │    │
  │   SAFETY VERIFIER (MIR-style)   │───┘    │
  │ • Ownership & Move Semantics    │ errors │
  │ • Borrow Checker (Polonius)     │ in µs  │
  │ • Lifetimes over CFG edges      │        │
  │ • Zero unsafe / raw pointers    │        │
  └────────────────┬────────────────┘        │
                   │ (verified graph only)   │
                   ▼                         │
  ┌─────────────────────────────────┐        │
  │  BACKEND (Cranelift JIT / LLVM) │        │
  │  (optimization, SIMD, regalloc) │        │
  └────────────────┬────────────────┘        │
                   │ (in-memory machine code)│
                   ▼                         ▼
  ┌────────────────────────────────────────────────────────┐
  │           EXECUTION SANDBOX (Capability Host)          │
  │   Enforces capability manifest + runs Fuzzer / Tests   │
  └────────────────────────────────────────────────────────┘
```

---

## 4. IR Design & Rust-Style Memory Safety Gates

Low-level IRs such as plain LLVM IR erase ownership and operate on raw pointers — in `rustc`, memory and borrow rules are enforced higher up on **MIR (Mid-level IR)** before lowering to LLVM.

Accordingly, the IR graph mutated by the agent operates at a **typed MIR + Polonius** level:

### IR Graph Structure (Control-Flow Graph + SSA)
Programs are represented as graphs of Basic Blocks connected by control-flow edges, with values assigned once in SSA (*Static Single Assignment*) form:

```text
        [ Input: user_id: u64, amount: Decimal ]
                           │
                           ▼
              ┌───────────────────────────┐
              │  BLOCK 0 (entry)          │
              │  %1 = db_get(user_id)     │  (shared read-only borrow: &User)
              │  %2 = gt(%1.bal, amount)  │
              │  br %2, BLOCK_1, BLOCK_2  │
              └─────┬───────────────┬─────┘
               true │               │ false
          ┌─────────┘               └─────────┐
          ▼                                   ▼
┌────────────────────────┐          ┌────────────────────────┐
│  BLOCK 1 (then)        │          │  BLOCK 2 (else)        │
│  %3 = sub(%1.bal,      │          │  %4 = err(Insufficient)│
│           amount)      │          │  jmp BLOCK_3           │
│  %5 = ok(%3)           │          └───────────┬────────────┘
│  jmp BLOCK_3           │                      │
└─────────┬──────────────┘                      │
          └──────────────┐         ┌────────────┘
                         ▼         ▼
              ┌───────────────────────────┐
              │  BLOCK 3 (exit)           │
              │  %res = phi(%5, %4)       │
              │  drop(%1)                 │  (deterministic resource release)
              │  ret %res                 │
              └───────────────────────────┘
```

### Five Hard Verifier Gates (Before Machine Code Lowering)
1. **Ownership & Move Semantics** — every value node has a single owner at any point in the graph. Using a `ValueId` after a `Move` edge is rejected structurally.
2. **Borrow Checker (`&T` vs. `&mut T`)** — enforces either multiple shared read-only borrows or a single exclusive mutable borrow, preventing data races and aliasing bugs by construction.
3. **Graph-Based Lifetimes (Polonius Model)** — loan lifetimes are computed directly as reachability regions across CFG edges; no reference can outlive its owner along any execution path.
4. **Deterministic `Drop` (Zero Garbage Collection)** — the compiler automatically inserts resource deallocation instructions at the end of each value's live range, delivering C/Rust-class latency without GC pauses.
5. **No `unsafe` Escape Hatch** — the agent API exposes neither raw pointers nor ambient syscalls. All external I/O goes exclusively through typed capability handles provided by the host runtime.

This gives the agent a microsecond *verifier-in-the-loop* returning exact `(BlockId, InstId)` diagnostics instead of text-based compiler errors.

---

## 5. Human Control & Review Model

Without human-authored source files, human oversight relies on three deterministic mechanisms that an AI cannot hallucinate or spoof:

1. **Capability-Based Sandbox Manifest (WASI-Style)**
   Humans approve a declarative manifest defining strict physical boundaries for each module (allowed network endpoints, filesystem isolation, read/write DB table scopes, RAM/CPU fuel limits). Even flawed logic inside the IR graph cannot exceed its granted capabilities.

2. **Contracts, Property-Based Fuzzing & Behavioral Diffs**
   - Humans specify business invariants (e.g., *sum of account balances before and after a transfer remains constant*, *function never panics*).
   - On every graph mutation, a property fuzzer executes thousands of generated inputs against the in-memory JIT-compiled function.
   - Instead of reviewing hundreds of lines of syntax diffs, humans review a **Behavioral Diff**: edge-case output deltas, capability changes, and execution time / memory allocation deltas.

3. **Deterministic Read-Only Projection**
   No manually maintained or LLM-summarized `.md` explanations of code behavior. Inspection tools **deterministically render human views directly from the live IR graph** (high-level pseudocode, CFG diagrams, taint/dataflow paths). Because the view is a pure function of the exact IR graph executed by the backend, documentation drift is impossible.

---

## 6. Minimal Proof of Concept (PoC) Status

Implemented `v0` PoC in Rust (`edition = "2024"`) using Cranelift `0.139`:
- [x] **Arena-based IR Graph (`Vec`-indexed `BlockId` / `ValueId`)** — `IrFunc → BasicBlock → Inst` mutated directly via a structured JSON Agent API (`src/ir.rs`, `src/api.rs`) with host-enforced privilege separation (`CapabilityManifest` owned strictly by the host/human layer), including integer division/remainder (`Div`, `Rem`), bitwise masking (`BitAnd`), and branchless scalar selection (`Select`).
- [x] **CFG Ownership & Borrow Verifier (`src/verify.rs`)** — SSA dominance, CFG reachability, single-owner `OwnedBuf` move tracking, symmetric cross-branch transfers, block-local NLL `&Buf` / `&mut Buf` loan interval checking, capability signature checking, and deterministic LIFO `Op::Drop` elaboration with structured `(BlockId, inst)` diagnostics.
- [x] **In-Memory Native Codegen (`cranelift-jit` + `cranelift-frontend`, `src/jit.rs`)** — RPO CFG lowering to native machine code (`aarch64` / `x86_64`) behind a crate-sealed `VerifiedFunc` token, `#[repr(C)]` runtime context with `catch_unwind` FFI guards, and `JITModule::free_memory()` teardown on `Drop`.
- [x] **Symbol-Table Capability Host + Fuel Metering (`src/jit.rs`)** — explicit host capability dispatch with runtime read/write handle enforcement (`CapCallContext` enforces read-only `&Buf` vs. mutable `&mut Buf`) plus per-block fuel metering and live-buffer caps.
- [x] **Deterministic Projection & Behavioral Diff (`src/projection.rs`, `src/diff.rs`, `tests/poc_e2e.rs`)** — anti-spoofing IR-to-pseudocode and Graphviz DOT renderers paired with boundary + randomized behavioral diffing and `proptest` soundness suites.
- [x] **Native Model Context Protocol (`--mcp`) Server (`src/mcp.rs`, `tests/mcp_e2e.rs`)** — zero-dependency MCP JSON-RPC 2.0 `stdio` server (`2025-06-18` / `2024-11-05`) exposing IR graph construction, `export_ir`, ownership/borrow verification, Cranelift JIT execution, deterministic projection, and behavioral diffing directly to LLM tool-calling clients while keeping `CapabilityManifest` strictly host-controlled (with optional `--arcade` capability host).
- [x] **Playable Pure-IR Arcade Showcase (`src/arcade.rs`, `examples/mario.ir.json`, `tests/mario_e2e.rs`)** — a 320×240 60 FPS Mario-style platformer stored solely as a verified `IrFunc` JSON graph (`examples/mario.ir.json`, zero game logic in `.rs` source files), JIT-compiled on startup and executed natively in an interactive `minifb` window (`--run-window`).
- [x] **Ahead-of-Time (AOT) Native Executable Compilation (`src/aot.rs`, `src/aot_runtime.c`, `cranelift-object`)** — compiles any verified arcade `IrFunc` graph into a standalone native binary (`--build <ir.json> [-o <out>]`) sharing 100% of Cranelift lowering, fuel metering, capability enforcement, and ownership verification with the JIT backend.

---

## 7. Repository Layout & Quickstart

```text
src/
├── ir.rs          # Typed SSA/CFG IR nodes (incl. Div, Rem, BitAnd, Select), manifest & arenas
├── verify.rs      # Ownership, NLL borrow intervals, dominance, and auto-drop elaboration
├── jit.rs         # Cranelift 0.139 native JIT backend, shared IR lowering, fuel & capability sandbox
├── aot.rs         # Cranelift ObjectModule AOT backend & native executable linker driver
├── aot_runtime.c  # Embedded C/Objective-C runtime shim (sandbox, headless runner, macOS AppKit window)
├── projection.rs  # Deterministic read-only pseudocode & Graphviz DOT projection
├── diff.rs        # Boundary + PRNG behavioral diffing across compiled revisions
├── api.rs         # Stateful JSON Agent API (draft mutation, verification gate, export_ir, exec)
├── arcade.rs      # 320×240 framebuffer, 256-slot RAM, and vault capability host for arcade IR
├── mcp.rs         # Native Model Context Protocol (MCP) JSON-RPC 2.0 stdio server
└── main.rs        # Showcase CLI, --mcp / --json-rpc (--arcade), --project-file, --run-window & --build
examples/
└── mario.ir.json  # Pure serialized IrFunc graph for a playable Mario-style platformer
tests/
├── poc_e2e.rs     # Property-based fuzzing (proptest), differential oracle, and E2E tests
├── mcp_e2e.rs     # MCP protocol negotiation, schema invariants, security, and stdio E2E tests
└── mario_e2e.rs   # Headless gameplay, JIT/AOT parity, verification, and --mcp --arcade E2E tests
```

### Play & Inspect the Pure-IR Mario Platformer (`examples/mario.ir.json`)

`examples/mario.ir.json` is a verified `IrFunc` graph (`mario_frame(tick, input) -> score`) with **zero game code in `.rs` files**. It uses `ram.load`/`ram.store`, `gfx.clear`/`gfx.rect`, and an `OwnedBuf` (`AllocBuf` → `BorrowMut` → `vault.accumulate` → `BorrowShared` → `vault.inspect` → `[auto-drop]`) every frame.

Launch the playable 60 FPS window via JIT (requires the default `window` feature):

```bash
cargo run --release -- --run-window examples/mario.ir.json
```

Or compile it Ahead-of-Time (AOT) into a standalone native executable with zero Rust/Cargo runtime dependency (works even with `--no-default-features`):

```bash
cargo run --release -- --build examples/mario.ir.json -o ./mario && ./mario
```

You can also run any AOT-compiled arcade binary headlessly for deterministic verification (prints a JSON summary including a 64-bit FNV-1a framebuffer hash):

```bash
ANC_HEADLESS_FRAMES=180 ANC_HEADLESS_INPUT=6 ./mario
```

Controls:
- `←` / `→` or `A` / `D` — move left / right
- `Space` / `↑` / `W` — jump (rising-edge + variable jump height)
- `R` — restart level
- `Esc` — quit

Render the deterministic read-only pseudocode projection of any `.ir.json` artifact (verified against the arcade manifest):

```bash
cargo run --release -- --project-file examples/mario.ir.json
```

### Run the 5-Stage End-to-End Walkthrough

```bash
cargo run
```

Print the verified v2 Control-Flow Graph in Graphviz DOT format:

```bash
cargo run -- --dot
```

### Connect an LLM via Model Context Protocol (`--mcp`)

Install the binary onto your `PATH` (from a local clone or directly from GitHub):

```bash
cargo install --path .
# or directly from GitHub:
cargo install --git https://github.com/Open-Makers/agent-native-compiler
```

Register the MCP server in **GitHub Copilot CLI** with a single command (saved to `~/.copilot/mcp-config.json`):

```bash
copilot mcp add agent-native-compiler -- agent-native-compiler --mcp
```

Inside an already running Copilot CLI session, run `/mcp reload` (and optionally pass `--allow-all-mcp-server-instructions` when launching `copilot` so the server's IR workflow instructions are injected into the system prompt). For a one-off session without persisting configuration:

```bash
copilot --additional-mcp-config '{"mcpServers":{"agent-native-compiler":{"type":"local","command":"agent-native-compiler","args":["--mcp"]}}}'
```

For workspace-scoped configuration (`.mcp.json` in GitHub Copilot CLI, Claude Code, Cursor, or Orca):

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

Exposed MCP tools (`set_manifest` is intentionally withheld so the LLM cannot escalate its own host capabilities; pass `--arcade` alongside `--mcp` or `--json-rpc` to bind the `320×240` arcade capability host):
- `get_manifest` — inspect host-granted capability names and parameter/return signatures (`CapSig`).
- `begin_function`, `add_block`, `append_inst`, `set_terminator`, `load_ir` — construct or replace the draft SSA/CFG IR graph directly without source text.
- `commit` — run the MIR/Polonius-style ownership & borrow verifier, elaborate deterministic `Drop`s, and JIT-compile to native machine code via Cranelift (returns structured `(BlockId, inst)` errors on violation for in-band LLM self-repair).
- `execute` — invoke a compiled revision in RAM with fuel metering and capability-sandboxed memory access.
- `project` — render deterministic anti-spoofing `pseudocode` or Graphviz `dot` from any compiled revision.
- `export_ir` — export the active committed revision or current draft as a serialized `IrFunc` JSON graph.
- `behavioral_diff` — compare two compiled revisions across boundary inputs + deterministic PRNG fuzzing.

### Interactive JSON Agent API (`stdin` / `stdout`)

 Agents can construct, verify, JIT-compile, and execute IR functions directly over newline-delimited JSON without writing source text:

```bash
printf '%s\n' \
  '{"action":"begin_function","name":"add1","params":["I64"],"ret_ty":"I64"}' \
  '{"action":"append_inst","block":0,"result_ty":"I64","op":{"ConstI64":1}}' \
  '{"action":"append_inst","block":0,"result_ty":"I64","op":{"Add":[0,1]}}' \
  '{"action":"set_terminator","block":0,"terminator":{"Return":2}}' \
  '{"action":"commit"}' \
  '{"action":"execute","args":[41]}' \
  | cargo run --quiet -- --json-rpc
```

### Run Tests & Lints

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

