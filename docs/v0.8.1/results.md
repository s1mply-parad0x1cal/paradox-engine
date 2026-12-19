# Paradox Inference `v0.8.1` — Requalification Results Summary

- **Verdict:** `GATE_V8_1_B_PASS`
- **Frozen `csrc/` Tree:** `b7c2c831fbcd43c9192c97180ae31f93fe40587a`
- **Qualification Commit:** `cae803dc7a03d6a7f51d1974ff7ae806f7e38f13`
- **10-Target Compile Matrix:** `10/10 PASS` — `359` CUDA / `531` Wave32 HIP kernels (`0` register spills, `0` unmasked CUDA warp ops). *(Note: `v0.8.0` baseline was `357` CUDA / `529` Wave32 HIP kernels; `+2` kernels are `vis_quantize_q8_128_k` and `vis_dequant_q8_128_k`.)*

## 1. Gate Check Matrix

| Check | Status |
|---|---|
| `compile_matrix_10_targets_zero_spill` | `PASS` |
| `muse_52l_arena_map` | `PASS` |
| `muse_52l_r1_prefill_parity` | `PASS` |
| `r5_independent_python_penalty_oracle` | `PASS` |
| `muse_52l_r4_extended_rollbacks_and_server_replay` | `PASS` |
| `muse_40960_greedy_stoch_and_64k_bench` | `PASS` |
| `pdxv_6sidecar_disk_unpack_and_equal_byte_neg` | `PASS` |
| `multimodal_fidelity_and_pe_vit_multitile` | `PASS` |
| `http_6parent_and_cross_gpu_offload` | `PASS` |
| `paradox_probe_v027_with_vision_full_sha` | `PASS` |
| `v070_text_only_non_regression_5_models` | `PASS` |

## 2. Step 1 — `52L` `Muse-Glimmer-30B` & `R5` Oracle (`gfx1030` + `sm_61`)

- **Arena Map:** `13,522,272,256` B static arena, `global_13L_64k_kv=463,470,592` B, `swa_39L_2048_kv=43,450,368` B, `dflash_5L_2048_kv=22,282,240` B, `persistent_overlaps=0`, `alloc=1, free=1`.
- **`R1` Chunked Prefill Parity:** `10/10` PASS (ordinary & `--coexist` across `63, 64, 65, 512, 2048`; min cosine `0.99996200`).
- **`R5` Independent Python Penalty Oracle:** `PASS=True` (`presence`, `frequency`, `repetition` each alter token selection vs `zero_pen` and match `K=0 == hot K=4 == Python oracle` token-for-token).
- **`R4` Extended Rollbacks (`K=15`):** `96/96` bit-exact across `pos in (511, 2047, 2048, 4095, 65520, 65532)`; `M=9->10` split-K=`True`, confidence truncation=`True`, server replay/interrupt=`True`.
- **`40,960`-Token Greedy Parity:** `status=OK`, `divergences=0`, `gtt_delta=(0, 0)` B.
- **202,048-Vocab Stochastic Verifier:** `gfx1030=PASS` (`17/17`), `sm_61=PASS` (`17/17`), `mc_max_tvd=0.008544`.

### Fresh-Snapshot `Muse-Glimmer-30B` Depth Benchmarks (`gfx1030`, Synchronized Per-Mode Energy)

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `K=0 T=0` (tok/s / J/tok) | `hot K=4 T=0` (tok/s / J/tok) | `K=0 T=0.6` (tok/s / J/tok) | `hot K=4 T=0.6` (tok/s / J/tok) | GTT Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | 149.56 | 155.12 | 17.42 / 11.6871 | 23.73 / 8.2672 | 17.32 / 11.8308 | 24.19 / 7.95 | 0 B |
| `32768` | 64.16 | 65.17 | 9.68 / 16.1343 | 21.56 / 8.1832 | 9.67 / 16.1437 | 22.21 / 7.9127 | 0 B |
| `65536` | 38.74 | 39.1 | 6.42 / 21.4735 | 11.82 / 14.3494 | 6.42 / 21.4657 | 11.51 / 14.7194 | 0 B |

## 3. Step 2 — Multimodal Fidelity, 6-Parent HTTP & `v0.7.0` Non-Regression

- **`.pdxv v1` Disk-Byte Unpack (6/6 Sidecars):** `PASS=True`; equal-byte-size negative `parent_pdx_sha256` test `PASS=True`.
- **`vit-dump` vs Un-Tiled FP32 Python Reference (6/6):** `PASS=True`; min cosine `0.99999881`.
- **`50L` `PE_VIT` `1920x1072` Default vs Forced `kv_tile=64`:** `cos=0.99996436`, `max_abs=3.5`.
- **6-Parent Real HTTP & Cross-GPU Offload:** `PASS=True` (`10` HTTP server runs).
- **`paradox-probe v0.2.7 --with-vision` (Full SHA-256):** `cuda=PASS`, `rocm=PASS`.
- **`v0.7.0` Text-Only Non-Regression (5/5 Models):** `PASS=True`.
