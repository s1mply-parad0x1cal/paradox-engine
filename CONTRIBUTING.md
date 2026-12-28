# Contributing to Paradox Engine (Hybrid AI-Only Policy)

Paradox Engine operates under a **Hybrid AI-Only Contribution Policy**: humans author architectural specifications, threat/residency contracts, and physical silicon acceptance gates, while **100% of implementation code, GPU kernels, Rust UI code, schemas, and tests are authored by AI coding agents** under deterministic verification gates.

See [`docs/provenance.md`](docs/provenance.md) for project collaboration history and [`AGENTS.md`](AGENTS.md) for the mandatory build, zero-spill ISA, and sanitizer/fuzz contracts.

---

## 1. Tier-1 External Intake: Specification Issues & Hardware Receipts (No Direct External PRs)

Unsolicited external code pull requests are **never merged directly** and are automatically closed by [`.github/workflows/external-pr-gate.yml`](.github/workflows/external-pr-gate.yml) without checking out or executing untrusted PR code.

External contributors participate through two paths:

1. **Specification Issues ([`.github/ISSUE_TEMPLATE/spec_proposal.yml`](.github/ISSUE_TEMPLATE/spec_proposal.yml)):**
   Propose a bug root-cause specification, wire/protocol refinement, kernel optimization contract, or documentation fix with concrete invariants and acceptance criteria. Accepted specifications are executed by maintainers using an approved agent harness, verified on `L6` reference hardware, and credited to the proposer in the `Human-Spec-Author` commit trailer.
2. **Hardware Qualification Receipts ([`.github/ISSUE_TEMPLATE/hardware-qualification.yml`](.github/ISSUE_TEMPLATE/hardware-qualification.yml)):**
   Run `paradox-probe` (`>= v0.2.8`) on an `L1` or `L2` GPU target and attach the redacted `.zip` receipt bundle to promote an architecture tier (see [`docs/hardware-qualification.md`](docs/hardware-qualification.md)).

For security vulnerabilities, do **not** open a public issue; follow [`SECURITY.md`](SECURITY.md).

---

## 2. Approved Multi-Harness Roster

Maintainer and collaborator commits must be produced through one of the approved coding-agent harnesses enforced by `tools/ci/check_provenance.py`:

| `Agent-Harness` Token | Harness |
|---|---|
| `pdxh` | Paradox Harness (self-hosted dogfooding against local Paradox Engine workers) |
| `antigravity` | Google Antigravity |
| `codex-cli` | OpenAI Codex CLI |
| `pi` | Pi coding agent |
| `hermes` | Hermes Agent |
| `opencode` | OpenCode |

---

## 3. License, DCO v1.1 & Mandatory Provenance Trailers

All contributions are licensed under the [Apache License, Version 2.0](LICENSE). Human spec authors and maintainers certify origin and Apache-2.0 grant compliance under the [Developer Certificate of Origin (DCO) v1.1](https://developercertificate.org/) via `Signed-off-by`, paired with explicit human specification attribution (`Human-Spec-Author`).

Every non-merge commit must end with all five provenance trailers (validated in CI by `python3 tools/ci/check_provenance.py`):

```text
Agent-Harness: <pdxh|antigravity|codex-cli|pi|hermes|opencode>
Agent-Model: <provider/model-id>
Human-Spec-Author: <Name <email> or @github-handle>
Verification-Receipt: <make check-host / run_local_ci.sh / receipt path>
Signed-off-by: <Human Name <email@domain>>
```

### Test-Delta Requirement

Any non-merge commit that modifies `csrc/**`, `ui/src/**`, or `compiler/**` **must** also include a test modification under `tests/**` or `ui/tests/**` (or `*_test.rs`), unless the commit message explicitly declares a non-empty exemption marker:

```text
[no-test-delta: <concise reason, e.g. comment/formatting or existing exhaustive test coverage>]
```

---

## 4. Required Pre-Push Verification

Before opening or updating an authorized pull request, follow [`AGENTS.md`](AGENTS.md):

1. `make check-host` — Validates JSON Schemas (`tools/ci/check_manifests.py`), provenance rules (`tools/ci/check_provenance.py --self-test`), C++20/Python host suites (`tests/v93/`, `tests/v94/`), `FUZZ_RUNS=0` ASan/UBSan deterministic regressions, and `paradox-ui` Rust release tests.
2. `tools/ci/run_local_ci.sh --fast` (plus `--cuda all` / `--rocm all` whenever `csrc/`, headers, or `Makefile` change) — Verifies Ubuntu 24.04 container parity, 10-target zero-spill ISA bounds, and post-Volta `.sync.` warp masks.
