# Engineering Provenance, Upstream Credits & AI Collaboration History

Paradox Engine is developed under a **Hybrid AI-Only** engineering workflow: human-authored architectural specifications and bare-metal silicon qualification gates paired with 100% agent-authored implementation and verification suites. For ongoing commit-trailer requirements, approved harnesses, and external specification intake, see [`../CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## Engineering & AI Collaboration Disclosure

Paradox Engine was built through a human-directed, hardware-gated engineering workflow combining bare-metal validation with multi-model AI collaboration:

- **Human Direction, Hardware Testbed & Release Gates ([`s1mply-parad0x1cal`](https://github.com/s1mply-parad0x1cal)):** System objectives, static-arena and residency constraints, physical GPU operation (`GTX 1070 FE` & `RX 6900 XT`), and final release sign-off. Every milestone is gated by deterministic hardware receipts rather than trust—including 10-target zero-spill SASS/AMDGPU ISA audits, bit-exact unpack and speculative rollback checks, sealed `16,384`-token `BF16` teacher `KL` panels, and hardware `Joules/token` telemetry.
- **Gemini (`Carbon` / `Neon` / `Hydrogen`):** Systems architecture and phase orchestration, `.pdx v2` / `.pdxe` / `.pdxv` residency and roofline trade-off modeling, rate-distortion and speculative rejection-sampling analysis, cross-architecture failure forensics, and gate review.
- **Codex (`Astra` / `Sol`):** C++20, CUDA, Wave32 HIP, Rust (`paradox-ui`), and Python compiler/runtime implementation, kernel tuning, cross-compile matrix and `paradox-probe` harnesses, and automated verification suites.
- **Self-Hosted Dogfooding & Community Silicon:** Ongoing maintenance passes and harness workflows ([`paradox-harness` / `pdxh`](harnesses.md#paradox-harness-pdxh)) are dogfooded locally on `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `Gemma-4-12B-it` running directly inside Paradox Engine, alongside external GPU qualification receipts contributed by the community in [Issue #1](https://github.com/s1mply-parad0x1cal/paradox-engine/issues/1).

---

## Base Models & Ecosystem Tooling

Full license notices for all upstream models and third-party C/C++/Rust libraries are maintained in [`../NOTICE`](../NOTICE).

- **Google:** [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) and its [speculative assistant](https://huggingface.co/google/gemma-4-12B-it-assistant), plus [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) base checkpoint, tokenizer, and task configuration ([encoder notice](v0.7/embeddinggemma2/bundle/NOTICE)).
- **Meta (`Muse-Glimmer-30B`):** Upstream [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) and [`meta-models/Muse-Glimmer-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant) (`PE_VIT` vision tower, `MTP_DFLASH_16` block-diffusion drafter, and `ATEM` chat/tool-call template).
- **Qwen Team (Alibaba Cloud):** Upstream Apache-2.0 base checkpoints, tokenizers, and Jinja chat templates for [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B), [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B), and [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (including native `1L` multi-token prediction heads, `Qwen Sparse Attention`, and `Layer-2` bigram/trigram `Engram` tables).
- **`llama.cpp` ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)):** Reference GGUF implementation used as our pinned hardware baseline for `64K` memory residency, throughput, energy telemetry, and sealed-panel `KL` rate-distortion comparisons.
- **`llama-swap` ([`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap)):** Process-level local model router used for multi-model hot-swapping and deterministic static-arena eviction in live deployments.
- **GPU & Telemetry Toolchains:** NVIDIA CUDA (`nvcc`, `NVML`, `cuobjdump`/`nvdisasm` across `sm_61`–`sm_120`) and AMD ROCm / HIP (`hipcc` Wave32, `llvm-objdump`, Linux `amdgpu` / `KFD` `sysfs` & `hwmon` across `gfx1030`–`gfx1201`).

See [`architecture.md#foundational-research`](architecture.md#foundational-research) for foundational quantization, speculative decoding, hybrid recurrence, and device-PRNG literature citations.
