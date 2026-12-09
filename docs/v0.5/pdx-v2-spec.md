# `.pdx v2` Container & Runtime Architecture Specification (`paradox-inference v0.5.x`)

**Status:** Unified `.pdx v2` Specification (`.pdx v1` retired in `v0.5.1` on branch `codex/v0.5.1-pdx-v2-unify-power`)  
**Target Models:** Unified `.pdx v2` across dense/hybrid (`Qwen3.5-9B`, `Qwen3.5-27B`) and sparse/MoE (`Qwen4-35B-A3B` 16 GiB RX 6900 XT `64K` single-GPU runtime)

---

## 1. Container Header, Retirement of `.pdx v1`, & Single-Allocation Contract

1. **`DiskHeader` (Fixed 64 Bytes at Offset `0`, Page-Padded to `4096` B):**
   ```cpp
   struct DiskHeader {
       char     magic[8];              // "PDXIDP1\0"
       uint32_t version;               // 2 (.pdx v2 only; v1 rejected in engine >= v0.5.1)
       uint32_t directory_bytes;       // zlib-compressed JSON manifest at offset 4096
       uint64_t file_bytes;            // Exact file size on disk
       uint64_t arena_bytes;           // Single device cudaMalloc / hipMalloc arena (<= 13,705,961,472 B)
       uint8_t  directory_sha[32];     // SHA-256 of zlib directory payload
   };
   static_assert(sizeof(DiskHeader) == 64);
   ```
2. **Version Enforcement (`pdx_format_version == 2` Only):**
   - `paradox-run` and `paradox-probe` (`>= v0.5.1` / `>= v0.2.1`) strictly require `header.version == 2` and JSON `"pdx_format_version": 2`. Legacy `pdx_format_version == 1` containers fail fast with `unsupported_pdx_version (expected pdx_format_version == 2)`.
   - Top-level JSON metadata explicitly specifies:
     - `"pdx_format_version": 2`, `"format": "IDP-Trellis-v2"`, `"model_id"`, `"source_model"`
     - `"chat_template_family"`: `"qwen35"` | `"qwen4"` (drives `--render-chat auto` and HTTP `/v1/chat/completions` template rendering)
     - `"tokenizer_normalizer"`: `"NFC"` | `"NONE"`
     - `"engram_mode"`: `"NONE"` | `"PDXE_HOST_Q6"`
     - `"execution_plan"`: `{"topology": "dense_gqa" | "moe_qsa_hc", "use_replay": bool}`
     - `"slabs[]"`: 4,096-byte aligned extents (`offset % 4096 == 0`, `bytes % 4096 == 0`) for `SPINE`, `TRELLIS_TRUNK`, `BANDED_HEAD`, optional `EXPERT_BANK`, `ENGRAM` (`0 B` when `engram_mode == "NONE"` or `"PDXE_HOST_Q6"`), `HYBRID_STATE`, and `SCRATCHPAD`. Dense/hybrid images also carry `"hybrid_state_slices"` and `"scratchpad_slices"` sub-extent tables directly in JSON so the runtime has zero hardcoded file sizes or slice offsets.
3. **Single-Allocation Contract & Zero Host Repacking:**
   - The entire resident GPU footprint of `.pdx v2` (`weights + KV/QSA/GDN state + scratchpad`) lives in **one** contiguous device allocation (`arena_bytes <= 13,705,961,472` B = `12.765 GiB`, leaving `>= 2.48 GiB` headroom on a 16 GiB RX 6900 XT for desktop/compositor coexistence).
   - Weight words, `FP16` scales, `FWHT-128` trellis tables, compacted `EXPERT_BANK` blocks, and `ENGRAM` slabs are stored in identical little-endian warp/wave32-native `uint32_t` / `uint16_t` / `uint8_t` layouts for **both** CUDA (`sm_61..sm_120`) and HIP (`gfx1030..gfx1201`) with **zero host-side byte swapping or repacking** at load time.

---

## 2. Generic Per-Layer Block-Descriptor Opcode Table

Rather than hardcoding geometry tables in the runtime, `.pdx v2` declares an explicit ordered `layers[]` table inside `model_descriptor` (`0..L-1` trunk + `[L]` `MTP`), where each entry specifies ordered opcodes executed on `[T, hc_count, hidden_size]`:

| Opcode | Parameters (`params`) | Execution Semantics |
|---|---|---|
| `STD_RESIDUAL_1S` | `hc=1`, `hidden=4096\|5120`, `zero_centered=true`, `eps=1e-6` | Standard single-stream (`hc=1`) RMSNorm (`1 + w`) + residual add for dense/hybrid models (`Qwen3.5-9B`, `Qwen3.5-27B`). |
| `HYPER_RESIDUAL_4x2048_R256` | `hc=4`, `hidden=2048`, `lowrank=256`, `zero_centered=true`, `eps=1e-6` | Grouped RMSNorm (`1 + w`) across `hc=4` streams, rank-`256` `SiLU` bottleneck scaled by `1/4`, `sigmoid` gate mean-collapse to `[T, 2048]`, and post-block `2 * sigmoid(inject)` scatter add into `[T, 4, 2048]`. Final output head sets `inject=null` (`hyper_connection_mixer`). |
| `ENGRAM_8B_8T` | `layer_id=1`, `rows=160003584`, `head_dim=128`, `ngram=3`, `heads_per=8`, `multipliers[3]`, `offsets[16]`, `vocab_sizes[16]`, `conv_kernel=4`, `dilation=3`, `residency_mode="PDXE_HOST_Q6" \| "PDXE_HOST_Q4" \| "RESERVED_VRAM_SLAB"` | Computes deterministic `16`-hash (`8` bigram + `8` trigram, EOS `248044` window reset) row indices from token IDs; gathers/reconstructs concatenated `[M, 2048]` (`16 x 128`, `M * 4,096 B` BF16) PLE embedding via `PDXE_HOST_Q6` sidecar CPU `mmap` + single `2 MiB` pinned DMA staging buffer async H2D overlapped across Layer 0 (note: `RESERVED_VRAM_SLAB` GPU kernels are omitted; `engram_mode="NONE"` disables Engram with `0 B` H2D); applies `key_proj` / `value_proj`, `sgn*sqrt(|s|)` gate, and `dilation=3` depthwise causal `conv1d + SiLU` residual add. |
| `GDN_2_1` | `nk=16`, `nv=32`, `kd=128`, `vd=128`, `conv_kernel=4`, `output_gate="silu"\|"sigmoid"` | Gated DeltaNet `2x` V-per-K grouped recurrence (`in_proj_qkv`/`in_proj_z` or split `qkvz`/`ba`, causal `K=4` `conv1d + SiLU`, `L2`-norm `q, k`, `softplus` decay & `sigmoid` beta, `linear_attn.norm * act(z)` -> `out_proj`). |
| `GDN_3_1` | `nk=16`, `nv=48`, `kd=128`, `vd=128`, `conv_kernel=4`, `output_gate="silu"` | Gated DeltaNet `3x` V-per-K grouped recurrence for `Qwen3.5-27B` (`H=5120`, `48` linear layers, `replay` state verification at decode). |
| `GQA_4_1` | `nq=16`, `nkv=4`, `head_dim=256`, `rotary_dim=64`, `attn_output_gate=true` | Dense/hybrid gated GQA (`4:1` query-to-KV ratio, NeoX partial IMRoPE, `q/k_norm`, `sigmoid(gate) * o_proj`) for `Qwen3.5-9B`. |
| `GQA_6_1` | `nq=24`, `nkv=4`, `head_dim=256`, `rotary_dim=64`, `attn_output_gate=true` | Dense/hybrid gated GQA (`6:1` query-to-KV ratio, `prefill_queries=8`, `64K` `Q8_0` KV ring) for `Qwen3.5-27B`. |
| `QSA_8_1_IDX4` | `nq=16`, `nkv=2`, `head_dim=256`, `rotary_dim=64`, `theta=1e7`, `pairing="neox_half"`, `idx_nq=4`, `idx_hd=128`, `compress_ratio=4`, `budget_tok=2048` | Stage 1: `index_qk_proj` (`[640, 2048]`), mean-pool raw K over `4`-token blocks (`k_layernorm` `+1`, IMRoPE at block start `4b`), `ReLU(q_idx @ k_pool^T)` top-`512` pools + active tail. Stage 2: interleaved `[Q\|Gate]` (`[8192, 2048]`), `q/k_norm` (`+1`), NeoX half-split partial IMRoPE, exact `Q8_0` sparse KV gather, and `sigmoid(gate) * o_proj`. |
| `FFN_DENSE_SWIGLU` | `inter_dim=12288\|17408`, `fwht=128` | Dense SwiGLU MLP (`SiLU(gate_proj(x)) * up_proj(x)` -> `FWHT-128` `down_proj(y)`) for `Qwen3.5-9B` and `Qwen3.5-27B`. |
| `MOE_256_8_1` | `n_experts=256`, `topk=8`, `norm_topk=true`, `inter_dim=512`, `shared_inter_dim=512`, `fwht=128` | Router `softmax` top-`8` + renormalize; device compaction for `M=1..9` (`(expert_id, tok_idx, weight)` touching only active experts) or tiled `LDS`/`smem` Grouped-GEMM for `M=128/512`; `SiLU(gate)*up` + `FWHT-128` (`4` blocks) `down_proj`; adds `sigmoid(shared_expert_gate) * shared_expert(x)`. |
| `MTP_DENSE_1L` | `nextn_layers=1`, `ops=["GQA_4_1"\|"GQA_6_1", "FFN_DENSE_SWIGLU"]` | Single dense/hybrid Next-Token-Prediction head (`fc([pre_fc_norm_embedding(e_next), pre_fc_norm_hidden(h)])` -> `1` gated GQA+SwiGLU block -> `lm_head`). |
| `MTP_GRAFT_1L` | `nextn_layers=1`, `ops=["QSA_8_1_IDX4", "MOE_256_8_1"]` | Takes `cat(pre_fc_norm_embedding(e_next), pre_fc_norm_hidden(res_hc))` -> `fc_embedding + fc_hidden` -> `1` QSA+MoE block (`mtp.layers.0`) -> `mtp.hyper_connection_mixer` -> shared `lm_head`. |

---

## 3. Page-Aligned Arena Slab Layout (`4096`-Byte Boundary Contract)

Every slab in the single contiguous device arena starts at a `4096`-byte-aligned offset (`arena_offset % 4096 == 0`) with contiguous `[0 .. file_bytes)` file backing followed by zero-initialized device state/scratch `[file_bytes .. arena_bytes)`:

1. **`SPINE` (`BF16` scalars/norms/routers/indexers + `Q8_0` HC matrices):**
   - `BF16`: All 1D norms/scalars (`spine_scalars_norms`: `1,836,928` params = `3.50 MiB`: `hc_norm`, `q/k_norm`, `linear_attn.norm`, `ple.norm_*`, `pre_fc_norm_*`, `A_log`, `dt_bias`, `conv1d`, `shared_expert_gate`), plus sensitive 2D matrices kept exact in `BF16`: all `41` `mlp.gate.weight` (`256`-expert routers), all `82` `block_inject`, all `11` QSA `index_qk_proj` (`[640, 2048]`), and all `30` GDN `in_proj_a`/`in_proj_b`.
   - `Q8_0` (planar `int8[N, K]` + `fp16[N, K/32]` scales, `8.5 bpw`): `82` `hyper_connection*.input_mix_weight_{down,up}` and `mtp.hyper_connection_mixer.*` control matrices (`352.3M` params).
   - `@transform/` diagonals (`float32[K]` + `uint8[K/8]` sign bits) for `head`, `mtp-emb`, `mtp-hid`, and per-layer transforms (`l{i}.attn_in`, `l{i}.attn_out`, `l{i}.ffn_in`, `l{i}.shared_down`, `l{i}.moe_down`, `l1.ple_in`).
2. **`BANDED_HEAD` (`1,017,118,720` params = `248,320 x 2,048` untied `embed_tokens` + `lm_head`):**
   - Permutation-banded `Hot-32K` (`32,768` most frequent tokens at `Q6`, `rate = 24`, `6.125 bpw`) + `Cold-215K` (`rate = 10`, `2.625 bpw` trellis), occupying `376.2 MiB` with `int32` hot/cold scatter maps (`@map/embed_tokens`, `@map/lm_head`).
3. **`TRELLIS_TRUNK` (`~1.48B` params at `rate = 13..14` = `~595 MiB`):**
   - `rate = 13` (`3.375 bpw`) for all `GDN` (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `QSA` (`q_proj`, `k_proj`, `v_proj`, `o_proj`) projections across layers `0..39` and `40 (MTP)`.
   - `rate = 14` (`3.625 bpw`) for all `41` `shared_expert.{gate,up,down}_proj`, `layers.1.ple.{key_proj,value_proj}`, `mtp.fc_embedding`, and `mtp.fc_hidden`.
4. **`EXPERT_BANK` (`33,017,561,088` params = `41 x 256` routed `gate_up_proj` + `down_proj` = `~10.18 GiB`):**
   - `4096`-byte aligned per-layer bank indexed compactly per `(layer, proj)` (`82` descriptor entries, uniform per-layer `rate` and deterministic `expert_stride_bytes % 4096 == 0`).
   - Layers `{0, 1, 39, 40}` encoded at `rate = 11` (`2.875 bpw`, `753,664 B` / `376,832 B` per expert); layers `2..38` encoded at `rate = 10` (`2.625 bpw`, `688,128 B` / `344,064 B` per expert). Every `M=1` token touches `9` active experts (`~8` routed + shared) rather than `256`.
5. **`ENGRAM` Sidecar (`PDXE_HOST_Q6` / `PDXE_HOST_Q4`, Demand-Paged NVMe, & Single-Arena `--pdxe-vram` Residency):**
   - `.pdx v2` file-backed `ENGRAM` slab is **`0 B`** on disk; Engram payloads are distributed in a companion `.pdxe` file bound via `model_uuid` and `SHA-256`.
   - **Canonical `.pdxe` Header (`4096`-byte aligned at offset `0`):**
     - `magic = "PDXENG2\0"` (`8 B`), `version = 2` (`uint32_t`), `mode` (`1 = PDXE_HOST_Q6` or `2 = PDXE_HOST_Q4`, `uint32_t`), `num_rows = 160003584` (`uint64_t`), `head_dim = 128` (`uint32_t`), `group_size = 32` (`uint32_t`), `row_bytes` (`104` for `Q6`, `72` for `Q4`, `uint32_t`), `reserved = 0` (`uint32_t`), `data_offset = 4096` (`uint64_t`), `data_bytes` (`num_rows * row_bytes`, `uint64_t`), `data_sha256[32]`, `model_uuid[16]`, followed by JSON metadata up to offset `4096`.
     - **`mode = 1` (`PDXE_HOST_Q6`, `104 B/row`, `16,640,376,832 B` / `15.50 GiB`):** `uint16_t scales[4]` (`8 B`, group-32 symmetric FP16 scale `max(|x|)/31`) + `uint32_t bits[24]` (`96 B`, 6-bit unsigned `(q + 32)` packed `32` per `6` little-endian `uint32_t` words). Default host admission requires `MemAvailable >= 18.5 GiB`.
     - **`mode = 2` (`PDXE_HOST_Q4`, `72 B/row`, `11,520,262,144 B` / `10.73 GiB`):** `uint16_t scales[4]` (`8 B`, group-32 symmetric FP16 scale `max(|x|)/7`) + `uint32_t bits[16]` (`64 B`, 4-bit unsigned `(q + 8)` nibbles packed `8` per little-endian `uint32_t` word). Lowers full-cache host admission to `MemAvailable >= 12.48 GiB`.
   - **Three Runtime Residency Modes (`--pdxe-mode <host|demand-paged|vram|auto>`):**
     - **`host` (Default Zero-GTT Host `mmap` + `2 MiB` Pinned DMA):** Maps `.pdxe` in CPU `mmap(PROT_READ, MAP_PRIVATE)` (`0 B` `hipHostRegister` -> `0 B` `drm-memory-gtt` delta) and overlaps the deterministic `M * 4,096 B` (`4 KiB` at `M=1`, `36 KiB` at `M=9`, `2 MiB` at `M=512`) H2D copy across Layer `0` execution via a single `2 MiB` pinned staging buffer.
     - **`demand-paged` (`--pdxe-demand-paged`):** Advises `MADV_RANDOM` and relaxes the host `MemAvailable` admission floor to `512 MiB` for 16 GB RAM desktops and default WSL2 VM caps backed by NVMe storage (each step touches only `16` rows = `1.15–1.66 KiB`).
     - **`vram` (`--pdxe-vram`, Single-Arena GPU Residency):** Extends the **single** `StaticArena` allocation (`alloc=1, free=1`) by `align4096(data_bytes)` (`+10.73 GiB` for `Q4`, fitting `24 GiB` GPUs at `23.47 GiB` total `64K` arena; `+15.50 GiB` for `Q6`, fitting `>= 32 GiB` GPUs at `28.24 GiB` total `64K` arena), verifies streaming `SHA-256` during upload, closes the host file (`0 B` runtime host RAM / `0 B` pinned staging), and executes zero-spill on-device `v2_pdxe_vram_gather_k` (`0 B` H2D, `40 B/step` D2H).
6. **`HYBRID_STATE` (`64K` Zero-Allocation Context = `1,006.7 MiB` / `1,055,588,352 B`) & `SCRATCHPAD` (`192 MiB` / `201,326,592 B`):**
   - `QSA` `Q8_0` KV ring (`11` layers x `65,536` x `2` KV heads x `256` dims = `748.0 MiB`)
   - `QSA` Indexer cache (`11` layers x `[64K x 128B Q8 raw + 16K x 256B FP16 pooled]` = `132.0 MiB`)
   - `GDN` recurrent + conv state x 2 rollback slots (`30` layers = `125.6 MiB`)
   - `PLE` 9-step `8192`-D dilated conv ring x 2 + `32` `4`-stream turn checkpoints (`1.06 MiB`)

---

## 4. Device-Native Bit-Layout Invariant (CUDA & HIP)

Both CUDA (`sm_61..sm_120`) and HIP (`gfx1030..gfx1201`) consume identical `.pdx v2` byte streams:
- Super-tile weights pack 32-thread warp/wave32 lane assignments in `[tile_row_group][k_tile/4][lane]` `uint32_t` words so `ld.global.nc.v4.u32` / `global_load_dwordx4` requires **zero** runtime transposition.
- `FP16` (`__half` / `U16`) per-`FWHT-128` block scales align with matrix/expert group boundaries.
- Layer-1 `PLE` gathers `16 x 128`-D vectors in head-major concatenated order `[T, 16, 128]` matching `ple.key_proj.weight [8192, 2048]` and `ple.value_proj.weight [2048, 2048]` without transpose.
