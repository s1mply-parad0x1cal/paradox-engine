# Paradox Inference `v0.8.0` — `Muse-Glimmer-30B` & 6-Model `.pdxv v1` Multimodal Release Summary

**Phase Verdicts:** `GATE_V8_P0_PASS` · `GATE_V8_P1_PASS` · `GATE_V8_P2_PASS` · `GATE_V8_P3_PASS` · `GATE_V8_P4_PASS`  
**Final Gate Receipt:** [`docs/v0.8/receipts/p4/gate.json`](receipts/p4/gate.json)

---

## 1. Phase Gate Summary (`V8-P0` .. `V8-P4`)

| Phase | Scope & Key Verified Metrics | Receipts & Reports |
|---|---|---|
| **`V8-P0`** | Upstream `Muse-Glimmer-30B` (`52L` trunk + `5L` `DFlash` + `50L` `PE_VIT`) + 5 existing models audited; `llama.cpp` `Q4_K_M` baseline (`14.88 GiB` VRAM, `0.0155` nats KL); `muse-ledger-64k.json` (`v1.1`) & `vision-ledgers.json` frozen. | [`receipts/p0/gate.json`](receipts/p0/gate.json) · [`p0-results.md`](p0-results.md) |
| **`V8-P1`** | `Muse-Glimmer-30B-idp-v2-v0.8.pdx` (`12.0584 GiB`, `3.477 bpw` trunk + `2.452 bpw` `MTP_DFLASH_16`, `12.5936 GiB <= 12.60 GiB` `64K` arena); `456/456` matrices `0` unpack mismatches; sealed `16,384`-token `KL(BF16 \|\| PDX) = 0.034142` nats (`<= 0.0350`), `0 / 6,139` `p > 0.90` flips, `92.24%` top-1 agreement; disjoint `cal_80` (`0` shared 8-grams) + monotonic Stage 4B validation guard. | [`receipts/p1/gate.json`](receipts/p1/gate.json) · [`p1-results.md`](p1-results.md) |
| **`V8-P2`** | `RX 6900 XT` runtime `KL = 0.034069` (`delta = -0.000073`); `0 / 40,960` greedy `K=0` vs `Hot K*=4` divergences (`20.57 tok/s`, `3.048 tok/step`); `36/36` ring-wrap rollbacks (`pos in {511, 2047, 4095, 65532}`); `T=0.6` (`29.84 tok/s`) & `T=1.0` (`23.48 tok/s`) stochastic parity (`mc_max_tvd = 0.008544 <= 0.012`); `GTX 1070 FE` `L3` (`4/4` greedy, `9/9` rollbacks); `5/5` `v0.7.0` non-regression; `4K/32K/64K` bench (`28.24` / `13.59` / `12.64 tok/s` `Hot K*=4`, `0 B` GTT delta). | [`receipts/p2/gate.json`](receipts/p2/gate.json) · [`p2-results.md`](p2-results.md) |
| **`V8-P3`** | `6/6` `.pdxv v1` companion vision sidecars compiled (`0` unpack mismatches, parent-SHA fail-fast binding); `6/6` `vit-dump` parity (`mean_cos >= 0.999998`); `EmbeddingGemma-2` MRL `\|Delta nDCG@10\| <= 0.00474` (`768/512/256/128`); `5/5` VLM multimodal `Mean KL <= 0.02028` nats (`<= 0.0250`); `6/6` same-GPU `RX 6900 XT` (`Muse` `13.6994 GiB <= 13.75 GiB`, `0 B` GTT) & `3/3` `GTX 1070 FE`; cross-GPU `--vision-device` offload (`0` BF16 ULP diff, `32/32` greedy match). | [`receipts/p3/gate.json`](receipts/p3/gate.json) · [`p3-results.md`](p3-results.md) |
| **`V8-P4`** | `10/10` zero-spill compile matrix (`0` spills, `0` unmasked warps); offline Ubuntu `22.04` Jammy ELF portability (`GLIBC_2.34 <= 2.35`, `GLIBCXX_3.4.30`); `250,000`-run ASan+UBSan `image_io` + HTTP multimodal fuzz PASS (`0` crashes, `0` leaks); `4/4` 50-request multimodal stress + SSRF/admission (`0 B` `RssAnon`/VRAM/GTT delta, `< 5 ms` abort, `alloc=2, free=2`); `GTX 1070 FE` `P8` `4.889 W` (`10/10` cold wakes); cross-GPU `paradox-ui v0.8.0` co-observation (`0` GPU FDs, `0` idle commits); `5/5` `v0.7.0` non-regression + `2/2` clean-room `paradox-probe v0.2.7` ZIPs PASS (`0` PII leaks). | [`receipts/p4/gate.json`](receipts/p4/gate.json) |

---

## 2. `Gate V8-P4` Verification Highlights

- **10-Target Compile Matrix & Jammy ELF Portability:**
  - [`receipts/p4/compile-matrix.json`](receipts/p4/compile-matrix.json): `10/10` targets pass (`sm_61..sm_120`: `357` kernels each; `gfx1030..gfx1201`: `529` Wave32 kernels each; `total_spills = 0`, `total_unmasked_cuda_warp_ops = 0`, `total_forbidden_dt_needed = 0`).
  - [`receipts/p4/elf-portability.json`](receipts/p4/elf-portability.json): Offline (`--network none`) Ubuntu `22.04` release builds pass `check_elf_portability.py` across all `10` CUDA + `10` HIP ELFs (`max_required.GLIBC = 2.34 <= 2.35`, `GLIBCXX <= 3.4.30`, `files_over_abi_ceiling = 0`, `build_host_path_count = 0`).
- **Multimodal Fuzzing, Air-Gapped SSRF & 50-Request Stress:**
  - [`receipts/p4/multimodal-fuzz.json`](receipts/p4/multimodal-fuzz.json): `250,000` libFuzzer+ASan+UBSan runs (`3,770` edges, `1,200` corpus units, `0` crashes/leaks).
  - [`receipts/p4/multimodal-stress.json`](receipts/p4/multimodal-stress.json): SSRF (`http://`, `https://`, `file://`) rejected `HTTP 400` with `0` outbound sockets; `--vision`-omitted image requests rejected `HTTP 400`; all `4` multimodal models (`Qwen3.5-2B`, `EmbeddingGemma-2-270M`, `Muse-Glimmer-30B`, `Qwen4-35B-A3B`) passed `50/50` requests with **`0 B` `rss_anon_delta_bytes`**, **`0 B` steady VRAM/GTT delta**, `alloc=2, free=2`, `arena_released = true`, `0 B` worker post-exit residue, `< 5 ms` disconnect aborts (`0.363–4.513 ms`), and `SHA-256` image-digest multi-turn prefix reuse.
- **`GTX 1070 FE` `P8` Residency, Cross-GPU `paradox-ui v0.8.0` & `paradox-probe v0.2.7`:**
  - [`receipts/p4/gtx1070-p8-idle-wake.json`](receipts/p4/gtx1070-p8-idle-wake.json): `Qwen3.5-2B` + `.pdxv` settled at **`P8` (`4.889 W <= 6.0 W`, `139/405 MHz`)** with `10/10` exact cold wakes (`5` fresh-image + `5` cached-prefix).
  - [`receipts/p4/cross-gpu-ui-offload.json`](receipts/p4/cross-gpu-ui-offload.json): `Muse-Glimmer-30B` on `0000:0a:00.0` + `--vision-device 0000:05:00.0` + `paradox-ui --both`: `0` GPU FDs, `0` GPU libs, `12.45 MiB` `RssAnon`, `82` active commits, `0` idle commits over `3.0 s`, `alloc=1, free=1` on trunk GPU.
  - [`receipts/p4/nonreg-v07-and-cleanroom-probe.json`](receipts/p4/nonreg-v07-and-cleanroom-probe.json): `5/5` `v0.7.0` non-regression models pass (`0` divergences); clean-room `/tmp` `paradox-probe 0.2.7` (`--with-vision`) passes all stages on both `cuda/sm_61` and `hip/gfx1030`, rejects mismatched parent SHAs, and produces `SHA256SUMS`-verified diagnostic ZIPs with `0` PII leaks.
