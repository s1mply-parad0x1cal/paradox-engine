# Qwen3.5-9B extended context on Pascal and RDNA2

## Choosing a context

Use the 64K default on the 8 GiB GTX 1070 FE and the 128K default on the 16 GiB RX 6900 XT. Use `--ctx-size 32768` for low-memory coexistence. The headless GTX completed 128K with text alone. A desktop, vision sidecar or second workload would consume part of the remaining margin.

The same 3,702,685,696-byte PDX v2 file feeds both backends. The loader resizes eight target KV rings, one MTP ring and the attention workspace before the single allocation. It retains the 24 recurrent states and reserves the first 16 overwritten rows per ring in existing checkpoint space. The logical limit may be non-power-of-two. Only physical KV addresses wrap. Causal bounds and the 64-channel partial rotary embedding use the absolute position.

## Populated limits

| Device | Tokens | Arena bytes | Peak process GiB | Min free MiB | Peak °C | Exit ms | Mixed split KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| [gfx1030](receipts/a/depth-gfx1030-32768.json) | 32,768 | 5,169,451,008 | 4.960 | 9509.3 | 76 | 19.0 | 0.00008344 |
| [gfx1030](receipts/a/depth-gfx1030-65536.json) | 65,536 | 5,875,675,136 | 5.618 | 8782.0 | 82 | 16.6 | 0.00017064 |
| [gfx1030](receipts/a/depth-gfx1030-131072.json) | 131,072 | 7,302,000,640 | 6.946 | 7485.0 | 86 | 17.2 | 0.00003105 |
| [sm_61](receipts/a/depth-sm_61-32768.json) | 32,768 | 5,169,451,008 | 4.920 | 3061.6 | 69 | 188.5 | 0.00011146 |
| [sm_61](receipts/a/depth-sm_61-65536.json) | 65,536 | 5,875,675,136 | 5.578 | 2387.6 | 78 | 173.6 | 0.00001608 |
| [sm_61](receipts/a/depth-sm_61-131072.json) | 131,072 | 7,302,000,640 | 6.906 | 1027.6 | 78 | 225.1 | 0.00015904 |

The thermal columns use Radeon junction temperature and NVIDIA GPU temperature. The Radeon ran at stock 281 W and 0 mV offset after PTM7950 installation. The watchdog pauses at 93°C and aborts at 100°C. The GTX guard requires at least 512 MiB free and stops at 88°C. Exit time includes process teardown. The sub-200 ms release criterion applies to the Radeon.

Each row used one allocation and one free. Timed resident memory had zero range on each device and Radeon process GTT had zero range. [The initial cold sweep](receipts/a/cold-dispatch.json) detected driver memory changes between first uses of different modes. The repeated sweep exercised all dispatches before recording steady memory. The CLI's coexist mode filled the prefix in chunks of 512. The timed extension ended 72 tokens before capacity and generated 64 more tokens. Each step transferred 0 B to the device and 40 B back to the host.

## What matched

- Every capacity on each device matched the greedy sequence in ten comparisons covering the full and hot heads at K = 1, 2, 4, 6 and 8. Each device and capacity also passed 27 forced commits, nine each at 511, 4,095 and four tokens before wrap. The test checks recurrent state, convolution history, hidden outputs, KV rows and the cursor after committing the root and each possible draft count.
- The 512-row and 256 + 256 paths matched byte for byte across hidden rows, recurrent state, convolution history, target KV and next logits. The irregular 75 + 9 + 7 + 421 path reproduced its own bytes and selected the same next token as 512 in all six cases. Its state and logits differed from 512. The table reports full-vocabulary next-token KL for that comparison. Short steps use a different recurrence and attention path. These observations do not establish equivalence of arbitrary partitions over long continuations.
- The [Ubuntu 22.04 audit](receipts/a/jammy.json) checked both executables on five CUDA and five Wave32 HIP targets with zero spills and zero unmasked CUDA warp operations. The highest required versions were GLIBC 2.34 and GLIBCXX 3.4.30.

## Session and bounds

[The Radeon session](receipts/a/cache-gfx1030.json) reused boundaries at 32,512, 33,024, 65,280, 65,792 and 130,816 tokens. [The Pascal session](receipts/a/cache-sm_61.json) covered the first three. In both sessions, changing a middle turn and the final question reset reuse to zero and changed the answer. Truncating to the original first exchange and then replaying the edit reused only 32,512 tokens and reproduced the edited answer. Every request matched its expected cached-token count. Overlong prompts returned HTTP 400.

The [Radeon](receipts/a/arena-gfx1030.json) and [Pascal](receipts/a/arena-sm_61.json) maps include a 65,537-token non-power-of-two allocation. Both CLIs rejected 0, −1, 131,073 and 262,145 before allocating. The CPU suite checked 13 capacities, three ring cycles and malformed layouts. The server parser and tokenizer passed 250,000 ASan/UBSan fuzz iterations.

An early 64K Pascal run exited successfully while a final process-status read raced with teardown. Its measurements were discarded. The monitor now requires a confirmed exit on a missing process status and the full 64K run was repeated.

See the [Phase A gate](receipts/a/gate.json) for the binaries and receipt digests.
