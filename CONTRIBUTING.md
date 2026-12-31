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

### Self-hosted changes and external specifications

For an approved external specification, start from a standalone clone of the target
repository with its own `.git/` directory. Use `pdxh` by default, credit the proposer
in `Human-Spec-Author`, and add `External-Spec: #<issue>` to the trailers. Keep the
original issue and acceptance criteria for review. Never check out an unsolicited
patch. Other approved harnesses retain the five-trailer workflow.

For `Agent-Harness: pdxh` (including a version such as `pdxh/1.1.1`), use
[pdxh v1.1.1](https://github.com/s1mply-parad0x1cal/paradox-harness/releases/tag/v1.1.1)
on Linux x86-64. The validator pins the release executable by SHA-256. Put it on
`PATH` or set `PDXH_BIN` to its absolute path. Keep generation and verification offline.
Set `umask 077` before recording the session's NDJSON in `.pdxh/events.ndjson` (mode 0600), run `make check-host` through the harness after
the last edit, and run any additional reviewer-selected checks. Close the session.
Before committing, generate the manifest against the current base.

```sh
set -eu
proof=.pdxh/exports/change.json
trailer=$(pdxh attest-pr --base HEAD --events .pdxh/events.ndjson --require-check 'make check-host' --out "$proof")
pdxh attest-pr --verify "$proof" --require-check 'make check-host'
digest=${trailer#Attestation-Digest: }
printf '%s\n' "$trailer"
mkdir -p attestations
cp -n "$proof" "attestations/$digest.json"
git add -- "attestations/$digest.json"
```

Include the printed `Attestation-Digest` trailer and the exact reviewed edits in
**one signed commit directly on the current base**. Regenerate after a rebase or
edit. Review the manifest for identifiers and sensitive paths. Keep ledgers and
event streams private. The stream digest is mandatory for external intake and
optional otherwise. For non-intake changes with a saved chat checkpoint, omit
`--events` if no stream was captured.

Verify the committed range with
`python3 tools/ci/check_provenance.py --base HEAD^ --head HEAD --require-events`
for external intake. Reviewers can append `--require-check 'exact command'` for
each additional check requested during generation. Verification compares
receipts without running their commands. CI rechecks PRs and pushes to main.
A merge must preserve the exact tree and both parents, or squash while preserving
all trailers, files and the base. Git signatures and trusted operator review
remain necessary. A digest alone cannot establish who performed the work.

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
