# Compression Quality & Downstream Task Evaluation (`paradox-inference v0.7.0`)

The historical decoder sections report the compression-fidelity, perplexity, and downstream task-accuracy evidence for Paradox Engine `.pdx v2` models (`Qwen3.5-9B`, `Qwen3.5-27B`, and `Qwen4-35B-A3B` with `PDXE_HOST_Q6` and `PDXE_HOST_Q4`), alongside direct comparisons against `BF16` reference teachers and `llama.cpp` `GGUF` quantization baselines.

## Text and code retrieval

[EmbeddingGemma 2](v0.7/embeddinggemma2/results.md) uses a bidirectional text encoder. The sealed panel contains 4,096 queries and 12,288 documents. At 768 dimensions the native nDCG@10 was 0.86773059 with an absolute change of 0.00001978 from the compiler reference. All 1,956 high-margin winners held. The 512, 256 and 128-dimensional prefixes passed the separate MRL gates after FP32 L2 normalization.

The [clean calibration image](v0.7/embeddinggemma2/p1-results.md) scored **78.9204** across 12 MTEB(Code, v1) tasks, 0.3497 points below BF16 and 0.6045 above Q4_0. An earlier image with evaluation overlap was superseded before scoring. [Native replay](v0.7/embeddinggemma2/p2-results.md) matched all 16,384 vectors across Pascal and RDNA2. [HTTP tests](v0.7/embeddinggemma2/receipts/p3/api-stress.json) checked each width against native vectors. The Wayland UI can report latency and energy without exposing the vectors.

## Decoder evidence

See the [2B results](v0.6/results.md) for the small decoder. The original decoder evaluations follow below.
- [`docs/benchmarks/quality-evaluation.json`](benchmarks/quality-evaluation.json) — Reproducible `WikiText-2` perplexity, OpenAI `HumanEval` (`164/164`), OpenAI `GSM8K` (`test[0:100]`), and `ToolUse-24` results.
- [`docs/benchmarks/qualified-silicon-summary.json`](benchmarks/qualified-silicon-summary.json) — Consolidated `L6` on-silicon throughput, VRAM residency, and `Joules/tok` receipts.
- [`manifests/models.json`](../manifests/models.json) — Per-model `sealed_panel_bf16_quality` summaries and SHA-256 artifact manifests.

---

## 1. Terminology: What Is Lossy vs. What Is Lossless

To avoid ambiguity when interpreting `.pdx v2` receipts:

1. **Ahead-of-Time Weight Compression (`2.77–3.12 bpw`) is LOSSY vs. `BF16`:**
   - `.pdx v2` applies role-aware precision allocation (`BF16`/`FP16`/`Q8_0` `SPINE`, `Hot-32K` `Q6` + cold trellis `BANDED_HEAD`, and FWHT-128 Cholesky-GPTQ + Viterbi trellis quantization + Stage 4B KL distillation across `TRELLIS_TRUNK` and `EXPERT_BANK`).
   - Like `3-bit` and `4-bit` `GGUF`/`AWQ`/`GPTQ`, this introduces a bounded, quantified divergence relative to the `16.00 bpw` `BF16` teacher (`0.0117–0.0595` nats mean KL on the `16,384`-token sealed panel) in exchange for fitting full `32K` (`9B` on `8 GiB` GPUs) and `64K` (`27B` and `35B-A3B` on `16 GiB` GPUs) inside a single static VRAM allocation with `0 B` GTT spill.
2. **`Hot K=6` Speculative Decoding is LOSSLESS vs. the `.pdx v2` Target Model:**
   - Speculative verification (`K=1..8`) is mathematically lossless with respect to the loaded `.pdx v2` target model:
     - **Greedy (`temperature = 0`):** Verified `0 / 40,960` token divergences against `K=0` greedy decode and `27 / 27` bit-exact forced state rollbacks across `GDN`, `GQA`/`QSA`, and `4`-stream `HyperConnection` states.
     - **Stochastic (`temperature > 0`):** On-device modified rejection sampling (`min(1, p(x)/q(x))` with normalized `(p - q)_+` residual resampling) preserves the exact target sampling distribution (`TVD <= 0.012` empirical Monte Carlo bound).
3. **`.pdx v1 -> .pdx v2` Container Transcoding (`v0.5.1`) is LOSSLESS:**
   - Upgrading `Qwen3.5-9B` and `Qwen3.5-27B` from `.pdx v1` to 4,096-byte page-aligned `.pdx v2` slabs performed `0` re-quantization and altered `0` packed weight or FP16 scale bits.

---

## 2. Sealed `16,384`-Position `BF16` Teacher Rate-Distortion (`KL(BF16 || Model)`)

Each decoder image below was evaluated before release on a sealed `64 x 256 = 16,384`-position held-out assistant token panel (`0` overlap with calibration trajectories) using full `248,320`-vocabulary `FP64` log-softmax `KL(P_BF16 || Q_Model)`. **High-confidence flips** count positions where the `BF16` teacher assigned `p_top1 > 0.90` and the quantized model predicted a different `argmax` token.

### 2.1 `Qwen/Qwen3.5-9B` (`32K` Context Envelope, `13,182` High-Confidence Teacher Positions)

| Format / Quantization | Image Size | Effective `bpw` | `32K` Peak VRAM (`RX 6900 XT`) | Mean `KL(BF16 \|\| Q)` (nats) | Top-1 Agreement | High-Confidence Flips (`p > 0.90`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-9B-idp-v2-v0.5.1.pdx` (`hip/gfx1030`)** | **`3.70 GB`** | **`3.12 bpw`** | **`5,082 MiB` (`5.17 GB` arena)** | **`0.01850`** | **`97.13%` (`470` flips)** | **`4 / 13,182` (`0.030%`)** |
| **`Qwen3.5-9B-idp-v2-v0.5.1.pdx` (`cuda/sm_61`)** | **`3.70 GB`** | **`3.12 bpw`** | **`5,066 MiB` (`5.17 GB` arena)** | **`0.01847`** | **`97.13%`** | **`4 / 13,182` (`0.030%`)** |
| `llama.cpp` `IQ3_M` (`gguf`) | `4.42 GB` | `~3.55 bpw` | `5,274 MiB` | `0.02755` | `96.65%` (`549` flips) | `19 / 13,182` (`0.144%`) |
| `llama.cpp` `Q3_K_M` (`gguf`) | `4.67 GB` | `~3.75 bpw` | `5,522 MiB` | `0.02671` | `96.93%` (`503` flips) | `8 / 13,182` (`0.061%`) |
| `llama.cpp` `Q4_K_S` (`gguf`) | `5.39 GB` | `~4.33 bpw` | `6,207 MiB` | `0.00600` | `98.51%` (`244` flips) | `1 / 13,182` (`0.008%`) |

### 2.2 `Qwen/Qwen3.5-27B` (`64K` Context Envelope on `16 GiB` VRAM, `12,552` High-Confidence Positions)

| Format / Quantization | Image Size | Effective `bpw` | Max All-GPU Context (`16 GiB`) | Mean `KL(BF16 \|\| Q)` (nats) | Top-1 Agreement | High-Confidence Flips (`p > 0.90`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-27B-idp-v2-v0.5.1.pdx` (`hip/gfx1030`)** | **`10.77 GB`** | **`3.11 bpw`** | **`65,536` (`13.71 GB` arena, `0` GTT)** | **`0.01173`** | **`97.43%` (`421` flips)** | **`0 / 12,552` (`0.000%`)** |
| `llama.cpp` `imatrix i1-IQ3_XXS` (`gguf`, `10.73 GB` file; distinct from Unsloth `12.00 GB` `UD-IQ3_XXS` PPL control) | `12.00 GB` (`UD-IQ3_XXS` control) | `~3.47 bpw` | `65,536` | `0.02200` | `96.81%` (`523` flips) | `6 / 12,552` (`0.048%`) |
| `llama.cpp` `imatrix IQ3_M` (`gguf`) | `13.45 GB` | `~3.89 bpw` | `32,768` (`OOM` @ `64K`) | `0.01135` | `97.69%` (`378` flips) | `4 / 12,552` (`0.032%`) |

### 2.3 `Qwen/Qwen4-35B-A3B` (`256`-Expert MoE + Layer-1 `160M x 128` Engram, `12,330` High-Confidence Positions)

| Format / Quantization | Backbone + Engram Size | Backbone `bpw` | `64K` All-GPU on `16 GiB`? | Mean `KL` (nats) | Median `KL` (nats) | Top-1 Agreement | High-Conf Flips |
|---|---|---:|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `PDXE_HOST_Q6`** | **`12.42 GB` + `16.64 GB`** | **`2.77 bpw`** | **Yes (`13.68 GB` VRAM arena, `0` GTT)** | **`0.05954`** | **`0.000502`** | **`95.15%`** | **`47 / 12,330` (`0.381%`)** |
| `llama.cpp` Unsloth `UD-IQ3_XXS` + `Q8_0` PLE | `17.21 GB` + `38.15 GB` | `3.84 bpw` | **No** (`OOM`; requires `n_cpu_moe=8..14`) | `0.03966` | — | `96.05%` | `38 / 12,330` (`0.308%`) |
| `llama.cpp` Unsloth `UD-IQ4_XS` + `Q8_0` PLE | `20.52 GB` + `38.15 GB` | `4.57 bpw` | **No** (`OOM`; requires `n_cpu_moe=14..20`) | `0.02466` | — | `97.08%` | `25 / 12,330` (`0.203%`) |
| `llama.cpp` Unsloth `UD-Q4_K_M` + `Q8_0` PLE | `23.66 GB` + `38.15 GB` | `5.27 bpw` | **No** (`OOM`; requires `n_cpu_moe=20..26`) | `0.01968` | — | `97.42%` | `21 / 12,330` (`0.170%`) |

> [!NOTE]
> **Why `Qwen4-35B-A3B` at `2.77 bpw` exhibits `0.000502` nats Median KL alongside `0.05954` nats Mean KL:**  
> To fit all `41 x 256 = 10,496` routed experts (`33.02B` parameters, `92%` of the non-Engram model) + `1L` `MTP` + `64K` `QSA/GDN` state simultaneously inside `12.74 GiB` VRAM (`0` CPU MoE offload, enabling `148.89 tok/s` `Hot K=6` at `64K` vs `28.5–36.3 tok/s` for CPU-offloaded `llama.cpp` GGUFs), interior routed experts (`L2..L38`) are allocated at `2.50 bpw` (`rate=10`), while always-active `GDN`/`QSA`/shared experts use `3.25–3.50 bpw` and router gates stay in exact `BF16`. Over half of all token positions experience `<= 0.000502` nats KL (`0.000083` nats median on tool-calling trajectories); the higher mean KL comes from discrete `top-8-of-256` router boundary switches on formatting tokens. Section 4 verifies that this heavy-tailed boundary behavior does **not** degrade downstream coding, math, or structured function-calling accuracy (`90.24–90.85%` `HumanEval`, `98–100%` `GSM8K`, `95.83–100%` `ToolUse-24`).

---

## 3. Reproducible `WikiText-2` Perplexity (`wikitext-2-raw-v1` `wiki.test.raw`, `ctx=512`)

All runs tokenize the exact same `1,290,590`-byte `wiki.test.raw` corpus (`SHA-256: 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`, `297,193` Qwen tokens -> `580` non-overlapping `512`-token windows) and accumulate exact `FP64` log-softmax negative log-likelihood over the second half of every window. Both `256`-target PPL (`pred_pos in [255, 510]`, `148,480` scored tokens) and `llama.cpp`-convention `255`-target PPL (`pred_pos in [256, 510]`, `147,900` scored tokens) are reported in [`docs/benchmarks/quality-evaluation.json`](benchmarks/quality-evaluation.json):

| Model / Artifact | Runtime & Target | Backbone (+ Sidecar) Size | `WikiText-2` PPL (`256`/chunk) | `WikiText-2` PPL (`llama.cpp` `255`/chunk) | Mean NLL (nats) | Next-Token Top-1 Acc |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-9B-idp-v2-v0.5.1.pdx`** | `paradox-run` (`hip/gfx1030`) | `3.70 GB` | **`9.4818`** | **`9.4750`** | `2.2494` | `52.08%` |
| **`Qwen3.5-9B-idp-v2-v0.5.1.pdx`** | `paradox-run` (`cuda/sm_61`) | `3.70 GB` | **`9.4784`** | **`9.4716`** | `2.2490` | `52.09%` |
| `Qwen3.5-9B-UD-IQ3_XXS.gguf` | `llama.cpp` (`hip/gfx1030`) | `4.10 GB` (`+10.8%`) | `8.7007` | `8.6939` | `2.1634` | `53.23%` |
| `Qwen3.5-9B-UD-Q3_K_XL.gguf` | `llama.cpp` (`hip/gfx1030`) | `4.90 GB` (`+32.4%`) | `8.4623` | `8.4561` | `2.1356` | `53.86%` |
| **`Qwen3.5-27B-idp-v2-v0.5.1.pdx`** | `paradox-run` (`hip/gfx1030`) | `10.77 GB` | **`7.7156`** | **`7.7126`** | `2.0433` | `55.18%` |
| `Qwen3.5-27B-UD-IQ3_XXS.gguf` | `llama.cpp` (`hip/gfx1030`) | `12.00 GB` (`+11.4%`) | `7.4141` | `7.4112` | `2.0034` | `55.84%` |
| **`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `PDXE_HOST_Q6`** | `paradox-run` (`hip/gfx1030`) | `12.42 GB` + `16.64 GB` | **`7.7901`** | **`7.7850`** | `2.0529` | `55.61%` |
| **`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `PDXE_HOST_Q4`** | `paradox-run` (`hip/gfx1030`) | `12.42 GB` + `11.52 GB` | **`7.7991`** | **`7.7942`** | `2.0540` | `55.67%` |

Key observations:
- **Cross-Vendor Numerical Determinism (`AMD RDNA2` vs. `NVIDIA Pascal`):** `Qwen3.5-9B-idp-v2-v0.5.1.pdx` differs by only **`0.00035` nats** mean NLL (`9.4818` vs. `9.4784` PPL across `148,480` tokens) between `hip/gfx1030` (`RX 6900 XT`) and `cuda/sm_61` (`GTX 1070 FE`).
- **`PDXE_HOST_Q4` vs. `PDXE_HOST_Q6` Fidelity (`v0.5.3`):** Switching `Qwen4-35B-A3B` from the `16.64 GB` `Q6` Engram sidecar to the new `11.52 GB` `Q4` sidecar (`-5.12 GB` smaller, enabling `12.48 GiB` host RAM admission and `23.47 GiB` single-arena `--pdxe-vram` on `24 GiB` GPUs) changes `WikiText-2` perplexity by only **`+0.0090` PPL** (`+0.00115` nats mean NLL).

---

## 4. Canonical Downstream Task Accuracy (`HumanEval`, `GSM8K`, `ToolUse-24`)

All downstream evaluations ran via the live OpenAI-compatible `/v1/chat/completions` HTTP endpoint at `temperature = 0.0` with `reasoning_effort = "off"` (`enable_thinking = false`) so scores reflect direct single-pass accuracy without multi-thousand-token scratchpad inflation:

- **OpenAI `HumanEval` (`164/164` full canonical Python benchmark, `SHA-256: b796127e...`):** Zero-shot function synthesis executed against canonical `check(entry_point)` unit tests (`pass@1`).
- **OpenAI `GSM8K` (`test[0:100]`, `SHA-256: 3730d312...`):** Zero-shot grade-school math exact numerical match (`Final Answer: <number>`).
- **Agentic `ToolUse-24` (`24` cases = `18` typed multi-tool calls + `6` abstention prompts):** Verifies structured `finish_reason == "tool_calls"`, exact tool selection across 4 JSON schemas, strict argument type/value validation (`string`, `integer`, `number`, `boolean`, `array`), and `0` false-positive tool invocations on general-knowledge prompts.

| Model / Configuration | `HumanEval` (`164` tasks `pass@1`) | `GSM8K` (`test[0:100]` EM) | `ToolUse-24` (`18` Call + `6` Abstain) | Effective End-to-End HTTP Decode Speed (`HumanEval` / `GSM8K`) |
|---|---:|---:|---:|---:|
| **`Qwen3.5-9B-idp-v2-v0.5.1.pdx` (`3.70 GB`, `paradox-run`)** | **`81.71%`** (`134/164`) | **`93.00%`** (`93/100`) | **`100.00%`** (`18/18`, `6/6`) | **`183.11` / `197.56 tok/s`** |
| `Qwen3.5-9B-UD-IQ3_XXS.gguf` (`4.10 GB`, `llama-server`) | `85.37%` (`140/164`) | `95.00%` (`95/100`) | `100.00%` (`18/18`, `6/6`) | `83.17` / `82.15 tok/s` |
| **`Qwen3.5-27B-idp-v2-v0.5.1.pdx` (`10.77 GB`, `paradox-run`)** | **`94.51%`** (`155/164`) | **`98.00%`** (`98/100`) | **`100.00%`** (`18/18`, `6/6`) | **`79.74` / `78.13 tok/s`** |
| **`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `PDXE_HOST_Q6` (`paradox-run`)** | **`90.24%`** (`148/164`) | **`100.00%`** (`100/100`) | **`95.83%`** (`17/18`, `6/6`) | **`138.21` / `120.18 tok/s`** |
| **`Qwen4-35B-A3B-idp-v2-v0.5.pdx` + `PDXE_HOST_Q4` (`paradox-run`)** | **`90.85%`** (`149/164`) | **`98.00%`** (`98/100`) | **`100.00%`** (`18/18`, `6/6`) | **`138.87` / `125.90 tok/s`** |

---

## 5. Reproducing Perplexity & Downstream Benchmarks

### 5.1 Standalone `WikiText-2` Perplexity CLI (`paradox-run ... perplexity`)

```sh
# 1. Encode wiki.test.raw into raw int32 token IDs using the model's tokenizer.json
python3 -c '
import struct, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
ids = tok.encode(open(sys.argv[2], encoding="utf-8").read(), add_special_tokens=False).ids
open(sys.argv[3], "wb").write(struct.pack(f"<{len(ids)}i", *ids))
' ./models/tokenizer.json ./wiki.test.raw /tmp/wiki_tokens.i32

# 2. Run exact FP64 log-softmax perplexity (ctx_len=512, stride=512)
./build/v0.5.3/hip-gfx1030/paradox-run --profile ./profiles/gfx1030.json \
  ./models/Qwen3.5-9B-idp-v2-v0.5.1.pdx perplexity /tmp/wiki_tokens.i32 512 512
```

### 5.2 Full Suite (`tools/eval_quality.py`)

Create a JSON benchmark plan listing local binary/model paths and invoke [`tools/eval_quality.py`](../tools/eval_quality.py):

```sh
cat > /tmp/eval_plan.json << 'EOF'
{
  "targets": [
    {
      "label": "Qwen4-35B-A3B-pdx-v2 + PDXE_HOST_Q4",
      "kind": "pdx",
      "exe": "./build/v0.5.3/hip-gfx1030/paradox-run",
      "profile": "./profiles/gfx1030.json",
      "pdx": "./models/Qwen4-35B-A3B-idp-v2-v0.5.pdx",
      "pdxe": "./models/Qwen4-35B-A3B-engram-q4-v0.5.3.pdxe",
      "pdxe_mode": "auto",
      "tokenizer": "./models/tokenizer.json",
      "ctx_size": 16384,
      "reasoning_effort": "off"
    }
  ]
}
EOF

python3 tools/eval_quality.py \
  --config-json /tmp/eval_plan.json \
  --wikitext ./wiki.test.raw \
  --humaneval-limit 164 \
  --gsm8k-limit 100 \
  --out /tmp/quality-results.json
```
