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

## 6. Minimal Proof of Concept (PoC) Plan

Target architecture for `v0` in ~1,000 lines of Rust using off-the-shelf building blocks:
- [ ] **Arena-based IR Graph (`slotmap` / `Vec`)** — `Module → Func → Block → Inst` addressed strictly by typed IDs (`BlockId`, `ValueId`) and mutated via a minimal JSON-RPC / MCP API.
- [ ] **CFG Ownership & Borrow Verifier** — dataflow liveness + move/borrow checking over CFG edges (or `polonius-engine`) with automatic `Drop` insertion and structured `(BlockId, InstId)` error reporting.
- [ ] **In-Memory Native Codegen (`cranelift-jit` + `cranelift-frontend`)** — 1:1 lowering from verified CFG/SSA blocks to `FunctionBuilder`, compiling to callable `extern "C" fn` pointers in milliseconds (deferring LLVM until AOT peak optimizations are needed).
- [ ] **Symbol-Table Capability Host + Fuel Metering** — host capabilities bound explicitly via `JITBuilder` symbol registration plus loop back-edge fuel decrements to bound CPU execution.
- [ ] **Deterministic Projection & Behavioral Diff (`Display`/DOT + `proptest`)** — pure IR-to-pseudocode/CFG renderer paired with `proptest` comparing old vs. new JIT function pointers across randomized inputs.
