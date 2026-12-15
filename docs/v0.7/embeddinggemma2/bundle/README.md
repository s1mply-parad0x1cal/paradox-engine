---
base_model: google/embeddinggemma-2
license: apache-2.0
library_name: paradox-engine
inference: false
pipeline_tag: feature-extraction
tags: [pdx, idp-trellis, paradox-engine, feature-extraction]
---

> **This PDX v2 image requires Paradox Engine v0.7.0 and the supplied tokenizer.** GGUF tools, Transformers and vLLM cannot load the image. It serves text and code only.

# EmbeddingGemma 2 · 270M

Use this bidirectional encoder to build a search index or compare text and code.
It produces one unit vector per input. Use the same model, task conventions
and vector width throughout an index. The worker has no chat, image, audio
or video endpoint.

[Google's EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e)
provides the Apache-2.0 weights, tokenizer and task settings. Paradox Engine
extracts the text encoder, quantizes it using IDP-Trellis with BF16 scales,
and calibrates it for retrieval at four Matryoshka (MRL) widths.
See `LICENSE` and `NOTICE` for attribution and changes.

## Size and measured performance

The 175,042,560-byte image and eight required companion files total
207,222,036 bytes before documentation and checksums. The single static
GPU arena occupies 360,681,472 bytes (343.97 MiB) at 8,192 packed tokens.
Process VRAM includes the runtime and driver.

| GPU | Serving VRAM | Query p95 | PDX vectors/s | Q8_0 vectors/s | Indexing speedup |
|---|---:|---:|---:|---:|---:|
| GTX 1070 FE (Pascal) | 454.00 MiB | 9.979 ms | 19.755 | 5.530 | 3.57× |
| RX 6900 XT (RDNA2) | 486.57 MiB | 6.556 ms | 33.765 | 19.624 | 1.72× |

The P2 comparison uses 768-dimensional vectors, 16 × 512-token indexing
batches and the fastest quality-qualified GGUF on each board. Radeon times
include matched thermal pacing. The native test adapter measures the encoder
path. HTTP latency also depends on tokenization, serialization and transport.

The clean calibration image scored **78.9204 on MTEB(Code, v1)** across 12 tasks,
0.3497 points below the BF16 teacher and 0.6045 above Q4_0. These are local
measurements. On a separate 4,096-query, 12,288-document panel, native 768d
nDCG@10 was 0.86773059. All 16,384 vectors matched bit for bit across both
GPUs. Accuracy and performance on other datasets or devices may differ.
See the [qualification reports](https://github.com/s1mply-parad0x1cal/paradox-engine/tree/v0.7.0/docs/v0.7/embeddinggemma2).

## Download and verify

From the [Paradox Engine](https://github.com/s1mply-parad0x1cal/paradox-engine)
v0.7.0 source root, use the immutable revision recorded in its manifest.
Keep the encoder tokenizer separate from decoder tokenizers.

```sh
rev=$(python3 -c 'import json; print(next(m["hf_revision"] for m in json.load(open("manifests/models.json"))["models"] if m["model_id"]=="EmbeddingGemma-2-270M-idp-v2-v0.7"))')
hf download s1mply-parad0x1cal/EmbeddingGemma-2-270M-IDP-PDX --revision "$rev" --local-dir models/eg2
(cd models/eg2 && sha256sum --strict -c SHA256SUMS)
```

## Qualify and serve

Choose `cuda sm_61 cuda:0` for GTX 1070 or `hip gfx1030 hip:0` for RX 6900 XT.
The example uses Pascal. Probe v0.2.6 checks operators, allocator accounting,
synthetic retrieval and the four normalized widths offline.

```sh
backend=cuda
arch=sm_61
device=cuda:0
make -j4 PARADOX_BACKEND="$backend" PARADOX_ARCH="$arch" all primitives
tools/paradox-probe --version
tools/paradox-probe --device "$device" --suite qualify --bin-dir build/v0.7 \
  --models-dir models/eg2 --models EmbeddingGemma-2-270M-idp-v2-v0.7 --out-dir build/eg2-probe
build/v0.7/"$backend-$arch"/paradox-run --serve --coexist --host 127.0.0.1 --port 0 \
  --profile profiles/"$arch".json --model models/eg2/EmbeddingGemma-2-270M-idp-v2-v0.7.pdx \
  --tokenizer models/eg2/tokenizer.json
```

## Search with the OpenAI-compatible API

Use the loopback port printed by the worker. Store the document vectors
and rank them by descending dot product with the query.

```python
import requests

port = int(input("Worker port? "))

def embed(text, task):
    r = requests.post(f"http://127.0.0.1:{port}/v1/embeddings", timeout=30,
        json={"model": "EmbeddingGemma-2-270M-idp-v2-v0.7", "input": text,
              "dimensions": 512, "task": task, "encoding_format": "float"})
    r.raise_for_status()
    return r.json()["data"][0]["embedding"]

document = embed("A bitset stores eight flags per byte.", "document")
query = embed("How many flags fit in one byte?", "query")
print(sum(x * y for x, y in zip(document, query)))
```

Omit `task` for raw or preformatted text. Managed text accepts `query`,
`code_query`, `document` (optional `title`), `sts`, `classification` or
`clustering`. Use either `task` or `prompt_name`. Managed requests reject
duplicate prefixes. Strings receive tokenizer boundary tokens. Integer ID
arrays are used verbatim in raw mode.

Send a single input or an ordered array of strings or token arrays.
Split batches above 32 items, 8,192 total tokens including prefixes and
boundaries, or 1 MiB of JSON. Oversized inputs are rejected without
truncation. The worker slices to 768 (default), 512, 256 or 128 dimensions
and L2-normalizes in FP32. For `encoding_format="base64"`, decode each
embedding as little-endian IEEE-754 float32.
