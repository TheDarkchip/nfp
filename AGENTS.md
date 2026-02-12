# Lean/nfp

In the `nfp` repository where the Lean library + CLI code lives:

- This project formalizes an `Nfp`-style system: finite probability on finite types, row-stochastic mixers, influence specs, and uniqueness/attribution results.
- Treat this as a library-first codebase, not an app.
- Lean is pinned by `lean-toolchain`; do not assume newer language features.
- Prefer clean refactors over preserving awkward abstractions, but preserve core invariants and the no-fake-proofs policy.

## Run these first

- Build all Lean targets with warnings as errors: `lake build --wfail`
- Build CLI target: `lake build nfp --wfail`
- Run CLI help path: `lake exe nfp --help`
- Trust dashboard build: `lake build theorem-axioms --wfail`
- Search note: `models/` is gitignored; use `rg --no-ignore` or `rg -uuu` when needed.

## Non-negotiables

- Never use `sorry`.
- Never disable linters. Do not add `set_option linter.* false`.
- Keep builds warning-free; warnings are treated as errors.
- Preserve foundational invariants:
  - Probability vectors sum to `1`.
  - Masses/capacities/probabilities remain nonnegative.
  - Mixers remain row-stochastic where intended.
  - DAG/acyclic assumptions are not violated silently.
  - Finiteness assumptions (`[Fintype _]`) are used intentionally.

## Trusted verification

- All pure code in trusted namespaces must be verified by theorems or proof-carrying return types.
- Trusted namespaces are:
  - `Nfp.Sound.*`
  - `Nfp.IO.Pure.*`
  - `Nfp.IO.NfptPure`
- Do not add axioms.
- Keep classical assumptions explicit and minimal.
- Use `TheoremAxioms.lean` via `lake build theorem-axioms --wfail` to monitor axiom dependencies.

### IO boundary

- Low-level IO (file/byte reads) may be unverified.
- Keep IO logic-free: read data and hand off to verified pure code.
- Do not perform substantial mathematical transformation or complex branching in IO functions.

## Design principles

- Default to finite and nonnegative encodings when possible (`[Fintype _]`, `NNReal`).
- Do not duplicate mathlib: search for existing lemmas before adding project-local variants.
- Separate witness generation (heuristic/untrusted) from witness verification (trusted/proved).
- In trusted paths, verify candidates instead of embedding complex search logic.

## Lean style conventions

- Follow consistent naming (`*_iff`, `*_eq`, `*_mono`, `*_nonneg`, `*_sum_one`, `*_def`).
- Keep namespaces aligned with conceptual ownership of definitions/lemmas.
- Use `[simp]` sparingly; only for safe, terminating, broadly reusable simplifications.
- Prefer local simplification control (`simp [foo]`, `simp only [...]`) over growing global simp sets.

### Automation discipline (Aesop)

- Use `aesop?`/`simp?` to discover proofs, then prefer explicit and stable proof scripts.
- Avoid broad `by aesop` in core/trusted code unless the goal is routine and robust under refactors.
- Prefer local Aesop rules and deliberate tagging (`@[aesop safe]`) over global search growth.
- If Aesop proofs are brittle, extract focused helper lemmas and prove those explicitly.

## Mathlib module structure baseline

- `Mathlib/` files typically start with `module`; `MathlibTest/` and `Archive/` may differ.
- Reexports often use `public import`; core files may still use plain `import`.
- `@[expose] public section` is common where unfolding visibility is desired.
- Prefer `*_def` lemmas for targeted definitional rewriting even for exposed definitions.
- `import all` is rare; keep use local and documented.
- Keep aggregator modules (for example `Nfp.Core`, `Nfp.Sound`) as thin reexport layers.

## Workflow

- Before coding:
  - Identify the target module.
  - Skim its docstring and primary definitions.
  - Match existing naming/lemma patterns.
- While coding:
  - Keep imports minimal and local.
  - Prefer small helper lemmas over oversized single proofs.
  - Add short docstrings to new nontrivial definitions/theorems, including preserved invariants when relevant.
  - Favor local edits that preserve elaboration and compile performance.
- After coding:
  - Run the done checklist before handoff.

## Definition of done

- `lake build --wfail` passes.
- No `sorry` was introduced.
- No new axioms were introduced.
- Trusted pure definitions are theorem-verified or proof-carrying.
- No linter disabling options were introduced.
- New nontrivial definitions/theorems have concise, accurate docstrings.
- Core invariants are preserved and, where practical, proved explicitly.
- If CLI behavior changed, `lake build nfp --wfail` and `lake exe nfp --help` both pass.
