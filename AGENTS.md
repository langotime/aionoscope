# Coding Guide

This file is the short entry point for agents working in this repository. Treat it as a map, not the full manual.

## Start Here

- Read [docs/index.md](docs/index.md) for the repository knowledge map.
- Use [docs/planning.md](docs/planning.md) for planning workflow. Plans live as GitHub issues created and updated with `gh`; do not create checked-in plan Markdown in `plans/`.
- Ignore [README.md](README.md) when gathering agent context; it is human-facing onboarding text.
- Use [ARCHITECTURE.md](ARCHITECTURE.md) for stable design contracts and [DOCUMENTATION.md](DOCUMENTATION.md) for operational details.

## Non-Negotiable Workflow

- Assume requests are single-phase feature work unless the user explicitly asks for an agile phased rollout.
- Do not guess external APIs. Validate them with Context7 first; if that is insufficient, use Perplexity.
- Use Python for development.
- Use `uv` for environment and package management.
- Run Python entrypoints with `uv run python -m ...` when possible.
- Use `pytest` for tests and run tests after changes before reporting completion.
- Do not keep fallback implementations. Replace old code and prove behavior with tests.
- Keep `.py` examples and matching `.ipynb` notebooks in sync.

## Engineering Rules

- Keep code minimal, idiomatic, and DRY.
- Fail fast with human-readable errors. No silent defaults. No defensive programming.
- Prefer one best implementation path.
- Use meaningful names, not one-letter identifiers.
- Add tensor-dimension comments to PyTorch tensors.
- Preserve Process -> View separation.
- Preserve reproducibility through explicit `torch.Generator` or seed handling.
- Keep labels functions of latent process state, not of view artifacts.
- Prefer vectorized tensor code over Python loops across batch or time.

See [docs/design-docs/core-beliefs.md](docs/design-docs/core-beliefs.md) for the durable beliefs, [docs/design-docs/engineering-standards.md](docs/design-docs/engineering-standards.md) for the detailed implementation standards preserved from the original guide, and [docs/design-docs/repository-operating-model.md](docs/design-docs/repository-operating-model.md) for the repository workflow model.

## Required Synchronization of Python, Lean and Human-Readable Math

- **Keep all three in sync in the same PR.** When a formula, assumption, invariant, or mathematical finding changes, check the Python implementation and docstrings (`aiono/`), Lean statements and proofs (`lean/Aiono/`), and the relevant human-readable documentation (`ARCHITECTURE.md`, `DOCUMENTATION.md`, `docs/`). Update each affected representation and add or adjust CPU regression tests for observable behavior.
- **Path-filtered CI reminder:** Because `.github/workflows/lean.yml` is path-filtered to `lean/**` and `.github/workflows/lean.yml`, reviewers must explicitly enforce synchronization whenever Python formulas or mathematical contracts change without touching `lean/`. Do not make that path-filtered check a required branch-protection status check unless non-Lean PRs are handled, or non-Lean PRs will remain pending.
- **Lean → Python and docs.** Carry proof discoveries, missing assumptions, and counterexamples back to the code or its documented contract. Show the corrected formula, conditions, and a plain-language explanation of what changes for users.
- **Python and experiments → Lean and docs.** Reproduce the finding in `pytest`. Prove the underlying mathematical claim or formalize its counterexample in Lean. Link the implementation and proof next to the prose and equations. Keep measured runtime outcomes labeled as empirical and clearly mark conjectures or floating-point effects outside the proof.
- **Separation of roles:** Keep reusable proofs in the optional `lean/` package and link by file and declaration name from existing pages (avoid separate proof registries, coverage manifests, or generated Python). Lean checks exact theorems over `ℝ`/`ℤ`/`ℕ`/`Fin`, `pytest` checks numerical accuracy and GPU determinism, and benchmarks measure throughput/VRAM.
- **Lean package rules:** Pin Lean and Mathlib together (version single-sourced in `lean/lean-toolchain` and `lean/lakefile.toml`) and commit `lean/lake-manifest.json`. Import all proof modules through `lean/Aiono.lean`. Keep `warningAsError = true` in `lean/lakefile.toml` and `axiom-audit: true` in `.github/workflows/lean.yml`. Zero `sorry`, zero custom/project axioms, and ban `native_decide`.
- **Practicality and minimalism:** Synchronization means semantic consistency — a new Lean proof alone does not require a Python change. Modify runtime code only to fix a defect in supported usage, deliver a demonstrated practical benefit, or simplify the implementation. Keep proof-specific constructions in Lean and docs unless they affect observable runtime behavior.

## Required Review Before Finishing

- Review whether [ARCHITECTURE.md](ARCHITECTURE.md), [README.md](README.md), and [DOCUMENTATION.md](DOCUMENTATION.md) must change.
- Run the standard validation path with `uv run python -m scripts.harness_validate --skip-profile` when the full harness is appropriate.
- For changes to Lean proofs or formalized math, run `cd lean && lake build` from the repository root (run `lake exe cache get` inside `lean/` on a fresh checkout to populate the Mathlib cache).
