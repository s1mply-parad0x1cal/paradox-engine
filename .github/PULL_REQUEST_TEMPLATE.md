> **Note:** Under the [Hybrid AI-Only Contribution Policy](../CONTRIBUTING.md), pull requests are accepted only from repository maintainers/collaborators executing approved coding-agent harnesses. External contributors should open a **Specification Issue** (`spec_proposal.yml`) or **Hardware Qualification Receipt** (`hardware-qualification.yml`) instead.

## Summary & Specification Link

- **Spec / Issue:** Refs #
- **Scope:**

## Hybrid AI-Only Provenance Trailers

Ensure every non-merge commit in this PR carries valid trailers (`python3 tools/ci/check_provenance.py --base <base> --head <head>`):

```text
Agent-Harness: <pdxh|antigravity|codex-cli|pi|hermes|opencode>
Agent-Model: <provider/model-id>
Human-Spec-Author: <Name <email> or @github-handle>
Verification-Receipt: <command or receipt path>
Signed-off-by: <Human Name <email@domain>>
```

- [ ] For `pdxh`, include one parent-bound v2 manifest and its `Attestation-Digest` trailer. For approved external specification intake, include `External-Spec` and bind the NDJSON digest. Keep raw events and the ledger private. See [self-hosted changes](../CONTRIBUTING.md#self-hosted-changes-and-external-specifications).
- [ ] Test delta included under `tests/**` or `ui/tests/**` (or explicit `[no-test-delta: <reason>]` declared if `csrc/**`, `ui/src/**`, or `compiler/**` changed).

## Verification Checklist

- [ ] `make check-host` passes (JSON Schemas, provenance self-test, C++20/Python host tests, `FUZZ_RUNS=0` ASan/UBSan regressions, `paradox-ui` Rust tests).
- [ ] `tools/ci/run_local_ci.sh --fast` passes (`--host --fuzz` 250k soak if parsers/fuzzers changed).
- [ ] If `csrc/`, kernel headers, or `Makefile` changed: 10-target CUDA (`sm_61..sm_120`) + Wave32 HIP (`gfx1030..gfx1201`) zero-spill & post-Volta `.sync.` warp-mask audits pass (`tools/ci/run_local_ci.sh --cuda all --rocm all`).
- [ ] Zero local user/home paths, usernames, hostnames, UUIDs, or tokens introduced.
