---
library_name: paradox-engine
license: apache-2.0
inference: false
base_model:
- google/gemma-4-12B-it
- google/gemma-4-12B-it-assistant
tags: [pdx, idp-trellis, paradox-engine, multimodal]
---

> **Requires Paradox Engine v0.9.0.** These static GPU images run with `paradox-run`. GGUF clients, Transformers and vLLM cannot load them directly.

# Gemma 4 12B IT with its official assistant

The text image includes the four-layer speculative assistant. The optional BF16 sidecar projects images and audio directly into the decoder. Use the tokenizer from this same revision. Verify the files before launching.

```sh
sha256sum --strict -c SHA256SUMS
paradox-run --serve --host 127.0.0.1 --port 8080 --coexist --ctx-size 262144 --spec-k 4 \
  --model Gemma-4-12B-it-idp-v2-v0.9.pdx --tokenizer tokenizer.json \
  --vision Gemma-4-12B-it-vision-v0.9.pdxv
```

Send text, inline image data URLs and base64 WAV files to `/v1/chat/completions`. Use mono 16 kHz PCM16 or float32 audio. Choose 70, 140, 280, 560 or 1120 visual tokens per image. Text-only serving can omit `--vision`.

On the 16 GiB Radeon RX 6900 XT the 262,144-position arenas reserve 10,566,828,032 bytes for text and 170,213,376 bytes for media. Allow extra room for driver and desktop use. The 8 GiB GTX 1070 does not fit this model.

The native decoder measured 0.022065 nats mean KL against the BF16 teacher on 16,384 held-out assistant positions. Top-1 changed at 520 positions, including 22 of 12,519 high-confidence positions. Greedy output matched K=4 speculative verification across 40,960 tokens. See the [qualification report](https://github.com/s1mply-parad0x1cal/paradox-engine/blob/v0.9.0/docs/v0.9/p2-results.md) for the protocol and limitations. Validate tool arguments before execution.

Derived from Google's Apache-2.0 [target](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) and [assistant](https://huggingface.co/google/gemma-4-12B-it-assistant/tree/3b0b0a4a3b31b5556516329227fb55f275c23c9f). Paradox Engine contributors converted and quantized the weights and packaged the projection sidecar. See LICENSE and NOTICE.
