# `.pdxv v1` Vision Sidecar Container & Runtime Specification (`paradox-inference v0.8.0`)

**Status:** Frozen at `Gate V8-P0` (Branch `feat/v0.8.0-muse-glimmer-pdxv`)  
**Scope:** Additive `.pdxv v1` companion vision encoders for all 6 multimodal Paradox models (`EmbeddingGemma-2-270M`, `Qwen3.5-2B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen4-35B-A3B`, `Muse-Glimmer-30B`), preserving 100% byte-identity of all published `.pdx v2` text/encoder artifacts.

---

## 1. Zero-Regression Contract & Separation of Concerns

1. **Optional Sidecar Attachment (`--vision <path.pdxv>`):**
   - Existing `.pdx v2` images remain unchanged on disk and in text/text-embedding operation.
   - When `--vision` is **omitted**: **`0 B` extra VRAM, `0 B` extra host RAM, `alloc=1, free=1`** unchanged.
   - When `--vision <path.pdxv>` is loaded **on the same GPU**: the runtime maps the file read-only (`O_RDONLY`), verifies container integrity, and performs **exactly one** contiguous `VISION_ARENA` allocation (`alloc=2, free=2` combined across trunk `.pdx` + sidecar `.pdxv`, **`0`** per-image dynamic device allocations during steady-state inference).
   - When **`--vision-device <dev>`** targets a secondary GPU (for example `--vision-device cuda:0` on a `GTX 1070 FE` paired with trunk on `hip:0` `RX 6900 XT`): `VISION_ARENA` is allocated on `<dev>` (`alloc=1` on vision GPU, **`0 B` extra VRAM** on the trunk GPU), transferring only the post-merger `[N_vis, d_model]` `BF16` visual embeddings (`N_vis * d_model * 2` bytes) via a single pre-allocated pinned staging buffer into the trunk's embedding scatter buffer prior to Layer `0`.

---

## 2. Binary Container Layout (`PDXVIS1\0`, `4096`-Byte Aligned)

1. **`PdxvDiskHeader` (`64` Bytes at Offset `0`, Page-Padded to `4,096` Bytes):**
   ```cpp
   struct PdxvDiskHeader {
       char     magic[8];              // "PDXVIS1\0"
       uint32_t version;               // 1 (.pdxv v1)
       uint32_t directory_bytes;       // zlib-compressed JSON manifest at offset 4096
       uint64_t file_bytes;            // Exact .pdxv file size on disk (% 4096 == 0)
       uint64_t vision_arena_bytes;    // Single static device VISION_ARENA size (% 4096 == 0)
       uint8_t  directory_sha256[32];  // SHA-256 of zlib directory payload
   };
   static_assert(sizeof(PdxvDiskHeader) == 64);
   ```
2. **Directory JSON Metadata (`offset = 4096 .. 4096 + directory_bytes`):**
   - `"pdxv_format_version": 1`, `"format": "PDX-Vision-v1"`
   - `"parent_model_id"`, `"parent_pdx_sha256"` (cryptographic binding verifying parent `.pdx v2` compatibility unless overridden explicitly during dev bring-up)
   - `"vision_operator"`: `"QWEN_MROPE_VIT"` | `"PE_VIT"` | `"GEMMA4_BIDIR_VIT"`
   - `"d_model"`: output projection dimension matching trunk `hidden_size` (`512`, `2048`, `4096`, `5120`, `6656`)
   - `"max_image_tokens"`: bounded output soft/visual token cap (`280` for `GEMMA4_BIDIR_VIT`; `4,096` for `QWEN_MROPE_VIT` and `PE_VIT`)
   - `"special_tokens"`: exact token IDs for framing & placeholder expansion (`vision_start_token_id` / `boi_token_id`, `image_token_id`, `vision_end_token_id` / `eoi_token_id`)
   - `"preprocessor"`: exact resize, patchify, normalization (`mean`, `std`, `rescale_factor`), and dynamic-resolution bounds
   - `"slabs[]"`: `4,096`-byte aligned extents (`offset % 4096 == 0`, `bytes % 4096 == 0`) with zero overlaps:
     * `VISION_HEADER`
     * `VISION_SPINE` (`BF16`/`FP32` patch conv weights/biases, `pos_embed` tables, LayerNorm/RMSNorm weights/biases, attention/MLP biases, `@transform` `FWHT-128` diagonals & sign bits)
     * `VISION_TRUNK` (ViT self-attention & MLP 2D weights quantized with `FWHT-128` trellis: `rate = 24` `6.125 bpw` on `EmbeddingGemma-2` & `Qwen3.5/4`; `rate = 16` `4.125 bpw` on `50L` `Muse-Glimmer-30B` `PE_VIT`)
     * `VISION_MERGER` (spatial pooler/pixel-shuffle + multimodal projector MLP at `Q6` `rate = 24` `6.125 bpw`)
     * `VISION_SCRATCH` (`zero_init`: static pre-allocated `FP32` activation, normalized `QKV`/window-mask, and `[max_image_tokens, d_model]` `BF16` handoff buffers)

---

## 3. Supported Operator Families & `FP32` Compute Mandate

All three ViT operators execute internal activations, residual additions, `LayerNorm`/`RMSNorm`, `GELU`/`SiLU`, and attention `Q*K^T` softmax **strictly in `FP32`** to prevent `FP16` (`65,504`) saturation across unbounded pre-LN residuals and `sqrt(d)` pooling scaling, converting strictly to `BF16` only on final `[N_vis, d_model]` projector output:

| Operator Opcode | Target Models | ViT Geometry & Key Semantics | Per-Image `max_image_tokens` |
|---|---|---|---|
| `QWEN_MROPE_VIT` | `Qwen3.5-2B` (`24L, 1024`), `Qwen3.5-9B` (`27L, 1152`), `Qwen3.5-27B` (`27L, 1152`), `Qwen4-35B-A3B` (`27L, 1152`) | `3D` temporal patch conv (`pt=2`, duplicated single-image frame or summed), `48x48` bilinear `align_corners` pos-embed, spatial `2x2` merge before MLP, interleaved `[t, h, w]` M-RoPE (`sections=[d/4,...]`, `theta=10000`), `gelu_pytorch_tanh` MLP (`linear_fc2` zero-padded `4304 -> 4352 = 34*128`), `2x2` `GELU` merger -> `d_model`. Separate per-checkpoint `.pdxv` (each model carries distinct fine-tuned ViT weights). | `4,096` (bounded resize within `VISION_SCRATCH`) |
| `PE_VIT` | `Muse-Glimmer-30B` | `50L` ViT-G/14 (`H=1536, I=8960, 16H, hd=96`, exact `erf`-GELU, `LayerNorm eps=1e-5`), `[1536, 1176]` patch embedder (`pt=2` sum -> `[1536, 3, 14, 14]`), `32x32` H/W-swapped bilinear pos-embed, `3:1` window-permutation + global attention (`sp_perm`/`inv_perm`, global every 4th + layer 49), `1`-indexed 2D RoPE (`theta=10000`), `2x2` pixel-shuffle downsample (`6144`) -> `6144 -> 4096 -> 4096` `erf`-GELU adapter -> `6656` projection. | `4,096` |
| `GEMMA4_BIDIR_VIT` | `EmbeddingGemma-2-270M` | `16L` (`H=768, I=3072, 12Q/12KV, hd=64`, `SwiGLU`, `4` RMSNorms + `q/k_norm`), pixels scaled as `2*(x/255)-1`, `16x16` patch proj, `[2, 10240, 768]` `(x,y)` pos table + axial NeoX 2D RoPE (`theta=100.0`, `kq_scale=1.0`), `3x3` avg-pool `* sqrt(768)` -> unscaled `RMSNorm(1e-6)` -> `embed_vision.embedding_projection [512, 768]`. Audio tower excluded (`0 B`). | `280` |

---

## 4. In-Tree Image Ingress & Zero Forbidden Dependencies

- Uses single-header in-tree `stb_image` / `stb_image_resize2` (strict integer overflow checks, `max_decoded_bytes = 64 MiB`, `max_dimension = 8192 px`, strict `base64` / `data:image/{png,jpeg,webp};base64,...` decoding inside HTTP `server.cpp`/`embeddings.cpp`, **zero** `file://` or `http(s)://` outbound fetches by default, **zero** external `libpng`/`libjpeg`/`libwebp`/`opencv` `DT_NEEDED` links).
- Deterministic host resize clamps oversized inputs to `max_image_tokens` (`280` or `<= 4,096`) before upload so `VISION_SCRATCH` never overflows and `alloc` remains strictly bounded at `alloc=2, free=2` (or `alloc=1` per GPU).

---

## 5. Companion Sidecar Ledgers & Qualification Thresholds (`V8-P3`)

| Sidecar `.pdxv` | Operator | File Size | Static `VISION_ARENA` | `V8-P3` Visual Token Cosine | `V8-P3` End-to-End Fidelity Gate |
|---|---|---:|---:|---|---|
| `EmbeddingGemma-2-270M-vision-v0.8.pdxv` | `GEMMA4_BIDIR_VIT` | `144.01 MiB` | **`208.01 MiB`** | `mean >= 0.995` (`min >= 0.990`) | MRL `768/512/256/128` cosine `>= 0.995`, retrieval `Delta nDCG@10 <= 0.005` |
| `Qwen3.5-2B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` | `249.03 MiB` | **`377.03 MiB`** | `mean >= 0.995` (`min >= 0.990`) | Multimodal sealed-panel `mean KL <= 0.025` nats vs BF16 teacher |
| `Qwen3.5-9B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` | `342.08 MiB` | **`470.08 MiB`** | `mean >= 0.995` (`min >= 0.990`) | Multimodal sealed-panel `mean KL <= 0.025` nats vs BF16 teacher |
| `Qwen3.5-27B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` | `345.53 MiB` | **`473.53 MiB`** | `mean >= 0.995` (`min >= 0.990`) | Multimodal sealed-panel `mean KL <= 0.025` nats vs BF16 teacher |
| `Qwen4-35B-A3B-vision-v0.8.pdxv` | `QWEN_MROPE_VIT` | `335.19 MiB` | **`463.19 MiB`** | `mean >= 0.995` (`min >= 0.990`) | Multimodal sealed-panel `mean KL <= 0.025` nats vs BF16 teacher |
| `Muse-Glimmer-30B-vision-v0.8.pdxv` | `PE_VIT` | `972.33 MiB` | **`1,132.33 MiB`** | `mean >= 0.995` (`min >= 0.990`) | Multimodal sealed-panel `mean KL <= 0.025` nats vs BF16 teacher |
