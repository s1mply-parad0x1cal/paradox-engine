# `paradox-inference v0.6.0` — Phase `V6-P0` (`Gate V6-P0`) Report

**Branch:** `feat/v0.6.0-qwen-2b-pdx`  
**Target Checkpoint:** `Qwen/Qwen3.5-2B` (`rev 15852e8c16360a2fea060d615a32b45270f8a8fc`, `Apache-2.0`)  
**Gate Verdict:** **`GATE_V6_P0_PASS`** (native `MTP_DENSE_1L` confirmed present; no upstream architectural trade-off pause required; proceeding directly to `V6-P1`)

---

## 1. Upstream Structural Audit (`docs/v0.6/receipts/p0/upstream-audit.json`)

Streamed `Qwen/Qwen3.5-2B` (`4,548,221,488` B single `.safetensors` shard, `632` tensors, `0` duplicate `~/.cache/huggingface/hub` copies) directly into `.p0-cache/v0.6/bf16/`:

1. **Tied Word Embeddings (`tie_word_embeddings: true`):**
   - `model.language_model.embed_tokens.weight` (`BF16 [248320, 2048]`, `508,559,360` params = **`27.02%`** of `1,882,043,776` text backbone params) is the sole vocabulary matrix; no separate `lm_head.weight` exists.
   - `.pdx v2` aliases a **single shared `BANDED_HEAD` slab** (`Hot-32K Q6` + `Cold-215K rate=15`, `267.1 MiB` total) for both embedding lookup and logit projection using the shared `@transform/head` orthogonal FWHT-128 diagonal and inverse scatter/gather maps (`@map/model.language_model.embed_tokens.weight` and `@map/lm_head.weight`), saving ~`267 MiB` of VRAM with `0` byte-range overlaps.
2. **Block Topology & Tile Alignment:**
   - `24` trunk layers: `18` `linear_attention` (`GDN_1_1`: `nk=16, nv=16, kd=128, vd=128, V:QK=1:1, conv_kernel=4`) + `6` `full_attention` (`GQA_4_1`: `nq=8, nkv=2, q_per_kv=4, head_dim=256, rotary_dim=64, attn_output_gate=true`, every 4th layer `{3, 7, 11, 15, 19, 23}`).
   - `hidden_size = 2048` (`2048 % 128 == 0`), `intermediate_size = 6144` (`6144 % 128 == 0`) — 100% exact `FWHT-128` alignment without padding.
   - Runtime updates identified for `V6-P2`: (i) `GDN_1_1` descriptor parse, (ii) `prepare_heads` V-head index fix (`h - nq - nkv` instead of `h % 4` for `nkv=2`), (iii) compact 2-head `KvRow2` (`544 B/row`, saving `499.1 MiB` at `64K`), (iv) generalized `embedding()` cold-band rate decoder for `rate in 10..16`, and (v) `tie_word_embeddings=true` `BANDED_HEAD` aliasing.
3. **Native `1L` `MTP` (`MTP_DENSE_1L`) Confirmed:**
   - All `15` native `mtp.*` tensors (`60,828,160` params: `mtp.fc`, `mtp.pre_fc_norm_{embedding,hidden}`, `mtp.norm`, `mtp.layers.0.*`) are present upstream (`mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false`). Compiling and aligning native `MTP_DENSE_1L` normally.
4. **Tokenizer & Chat Template Family:**
   - `tokenizer.json` (`SHA-256: 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`) is **bit-identical** to `Qwen3.5-9B` and `Qwen3.5-27B` (`normalizer: NFC`).
   - `chat_template.jinja` matches the `qwen35` template family identically (`<think>\n` vs `<think>\n\n</think>\n\n`), differing from `Qwen3.5-9B` only in defaulting omitted `enable_thinking` to `false`.

---

## 2. Dual-GPU Pinned `llama.cpp` Baseline (`docs/v0.6/receipts/p0/llamacpp-baseline.json`)

Pinned `llama.cpp` (`b12973-09f5f6d-sm61-gfx1030`), `unsloth/Qwen3.5-2B-GGUF` (`rev f6d5376be1ed`), `-fa on --cache-type-k q8_0 --cache-type-v q8_0`, no MTP:

| Device | Quant | Ctx | VRAM (MiB) | `pp512` (`tok/s`) | `pp2048` (`tok/s`) | `pp8192` (`tok/s`) | `tg128` `T=0` (`tok/s`, `J/t`) | `tg128` `T=0.6` (`tok/s`, `J/t`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `GTX 1070 FE (sm_61)` | `Q4_K_M` | `32K` | `1,674.0` | `1,750.0` | `2,031.0` | `1,868.9` | `90.09` (`1.507 J/t`) | `90.11` (`1.508 J/t`) |
| `GTX 1070 FE (sm_61)` | `Q4_K_M` | `64K` | `1,974.0` | `1,737.4` | `1,969.7` | `1,864.4` | `90.36` (`1.539 J/t`) | `90.49` (`1.555 J/t`) |
| `GTX 1070 FE (sm_61)` | `Q8_0` | `32K` | `2,372.0` | `2,087.7` | `2,393.3` | `2,175.1` | `73.82` (`1.741 J/t`) | `73.60` (`1.749 J/t`) |
| `GTX 1070 FE (sm_61)` | `Q8_0` | `64K` | `2,672.0` | `2,067.3` | `2,387.9` | `2,165.5` | `73.59` (`1.745 J/t`) | `73.63` (`1.755 J/t`) |
| `RX 6900 XT (gfx1030)` | `Q4_K_M` | `32K` | `1,749.9` | `3,743.2` | `6,329.5` | `6,174.2` | `197.49` (`0.978 J/t`) | `199.43` (`0.858 J/t`) |
| `RX 6900 XT (gfx1030)` | `Q4_K_M` | `64K` | `2,049.7` | `3,713.1` | `6,304.0` | `6,174.4` | `200.06` (`0.947 J/t`) | `198.63` (`0.918 J/t`) |
| `RX 6900 XT (gfx1030)` | `Q8_0` | `32K` | `2,446.8` | `5,580.0` | `7,980.7` | `7,770.6` | `156.51` (`1.151 J/t`) | `156.28` (`1.057 J/t`) |
| `RX 6900 XT (gfx1030)` | `Q8_0` | `64K` | `2,746.3` | `5,589.1` | `7,979.9` | `7,829.7` | `157.00` (`1.159 J/t`) | `156.88` (`1.061 J/t`) |

**Sealed `16,384`-Token `BF16` Panel Quality (`0` NaN/Inf, `11,560` high-confidence `p > 0.90` positions):**
- `Q4_K_M` (`1,280.8 MB`): **`Mean KL = 0.013291` nats**, `p99 = 0.1539`, `top1_agreement = 97.028%` (`487` flips), **`0` high-confidence flips**.
- `Q8_0` (`2,012.0 MB`): **`Mean KL = 0.000730` nats**, `p99 = 0.0088`, `top1_agreement = 99.054%` (`155` flips), **`0` high-confidence flips**.

---

## 3. Calibration Set, Sealed Panel & Sub-`2.25 GiB` `.pdx v2` Arena Ledger

- **Calibration & Panel (`docs/v0.6/receipts/p0/panel.json`, `teacher.json`):** `80`-chat calibration corpus (`64` train / `16` val: `32` coding, `20` tool, `15` math, **`12` multi-turn session compaction/summarization traces**, `1` technical) verified with **`0` overlap** across source IDs, rendered chats, normalized prompts/turns, and token prefixes against the `64 x 256` (`16,384`-position) sealed `Qwen3.5` panel. Peak teacher `RssAnon = 4.25 GiB` (`<= 32.0 GiB`).
- **Frozen `.pdx v2` `64K` Arena Ledger (`docs/v0.6/receipts/p0/ledger.json`):**
  - **Rate Policy:** Uniform `rate=16` (`4.125 bpw`) across all `24` trunk layers and native `1L` `MTP_DENSE_1L`; single tied `BANDED_HEAD` (`Hot-32K Q6` `6.125 bpw` + `Cold-215K rate=15` `3.875 bpw`). Mean effective rate: **`4.1373 bpw`** (`trunk+MTP = 4.1250 bpw`, `tied_head = 4.1719 bpw`).
  - **File Footprint (`.pdx v2` including native `1L` `MTP`):** **`964.22 MiB`** (`1,011,056,640` B — `21.1%` smaller than `Q4_K_M` GGUF's `1,280.8 MB`).
  - **Static `64K` VRAM Arena:** **`1,757.61 MiB` (`1.7164 GiB` / `1,842,987,008` B)** — **`546.39 MiB` below the `2.25 GiB` cap** (`SPINE 6.50 MiB` + `TRELLIS_TRUNK 690.12 MiB` + `BANDED_HEAD 267.10 MiB` + `64K HYBRID_STATE 486.75 MiB` + `SCRATCHPAD 306.64 MiB`).
  - **Static `32K` Arena Projection:** **`1,519.61 MiB` (`1.4840 GiB`)** — **`374.79 MiB` below the `1.85 GiB` cap**.
  - **Byte-Range Overlaps:** **`0`** across all `327` entries, slabs, `HYBRID_STATE`, and `SCRATCHPAD` slices.
