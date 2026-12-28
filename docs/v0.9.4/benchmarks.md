# Qwen3.5-9B · Three views of performance

On the RX 6900 XT, PDX led the populated 128K engine comparison on speculative decode. Q4_K_S finished the three warm 128K tasks faster with less energy. Both completed all three. An engine token rate alone cannot predict the cost of a tool round trip.

All Radeon comparisons used 281 W, 0 mV, a start junction of at most 45°C and a 100°C stop. The soft pacing threshold was 93°C. The GTX 1070 FE provides PDX anchors. These are local measurements with one worker. All energy figures integrate board power without subtracting idle power.

## Tier 1 · Populated-context engine timing

We used mixed-category panel token IDs. A prefix of capacity minus 584 tokens was already resident. PP measures 512 new tokens through first output. TG measures 64 further tokens. Both are in tokens/s. The two PDX versions have three rotations per cell. The two GGUF controls have one observation per cell with the same extracted draft for K=6. Rates use native timers for both engines. The final columns give the client wall time, board joules and peak VRAM for the speculative interval. Time and energy include local token-ID transport for llama.cpp. Each median is computed separately.

| Capacity | Runtime | PP K=0 | TG K=0 | PP K=6 | TG K=6 | 512 + 64 s | J | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | PDX 0.9.3 | 1310.62 | 70.38 | 1303.08 | 198.23 | 0.716 | 181.6 | 5078 |
| 32K | PDX 0.9.4 | 1310.05 | 70.45 | 1302.26 | 197.96 | 0.716 | 181.8 | 5079 |
| 32K | Q4_K_S | 1089.48 | 68.44 | 1040.06 | 122.37 | 1.023 | 263.6 | 6901 |
| 32K | IQ3_M | 1242.76 | 76.76 | 1160.73 | 126.30 | 0.956 | 244.5 | 6096 |
| 64K | PDX 0.9.3 | 965.21 | 64.55 | 961.12 | 140.42 | 0.989 | 258.9 | 5752 |
| 64K | PDX 0.9.4 | 965.22 | 64.69 | 961.04 | 140.57 | 0.988 | 259.2 | 5753 |
| 64K | Q4_K_S | 841.34 | 61.14 | 778.63 | 127.31 | 1.176 | 304.0 | 7745 |
| 64K | IQ3_M | 915.70 | 68.09 | 840.58 | 136.65 | 1.093 | 280.0 | 6939 |
| 128K | PDX 0.9.3 | 629.83 | 55.83 | 628.17 | 137.55 | 1.280 | 340.1 | 7113 |
| 128K | PDX 0.9.4 | 630.10 | 55.82 | 628.24 | 137.48 | 1.280 | 340.1 | 7113 |
| 128K | Q4_K_S | 566.67 | 50.56 | 512.57 | 82.00 | 1.808 | 471.9 | 9471 |
| 128K | IQ3_M | 598.28 | 54.88 | 537.92 | 87.11 | 1.716 | 445.7 | 8665 |

GTX 1070 FE populated-context anchors use the separate coexistence replay, one observation per depth.

| Capacity | PP K=0 | TG K=0 | PP K=6 | TG hot K=6 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 402.96 | 27.25 | 400.11 | 60.94 |
| 64K | 294.99 | 24.89 | 293.44 | 43.02 |
| 128K | Pending | Pending | Pending | Pending |

[All engine trials](receipts/b/tier1.json) · [v0.9.3 comparison and timing uncertainty](a-results.md)

## Tier 2 · Matched loopback HTTP and SSE

Each cell uses the same three initial requests captured from pdxh for prose, code and JSON. The prompts occupy about 92% of capacity. Cold permits less than 10% reuse, including common instructions. The next call repeats the request. These calls only propose tools. TTFT measures time to the first nonempty stream delta. Times and energy are medians of three.

| GPU | Context | Runtime | Cold TTFT s | Warm TTFT ms | Cold J | Warm J | Warm cache | Correct warm tool |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gfx1030 | 32K | PDX 0.9.4 | 19.14 | 575.0 | 5357.3 | 149.1 | 98.33% | 100.0% |
| gfx1030 | 32K | Q4_K_S | 21.38 | 89.8 | 6007.4 | 33.5 | 99.99% | 66.7% |
| gfx1030 | 32K | IQ3_M | 18.65 | 45.9 | 5291.8 | 12.0 | 99.99% | 33.3% |
| gfx1030 | 64K | PDX 0.9.4 | 45.99 | 687.6 | 12891.7 | 181.3 | 99.32% | 100.0% |
| gfx1030 | 64K | Q4_K_S | 52.65 | 107.2 | 14757.4 | 40.9 | 99.99% | 100.0% |
| gfx1030 | 64K | IQ3_M | 46.98 | 54.1 | 13229.5 | 15.1 | 99.99% | 33.3% |
| gfx1030 | 128K | PDX 0.9.4 | 122.63 | 686.1 | 34343.6 | 181.4 | 99.81% | 100.0% |
| gfx1030 | 128K | Q4_K_S | 142.18 | 137.1 | 39780.5 | 57.7 | 100.00% | 100.0% |
| gfx1030 | 128K | IQ3_M | 130.58 | 71.1 | 36611.4 | 115.8 | 100.00% | 66.7% |
| sm_61 | 32K | PDX 0.9.4 | 60.62 | 1909.4 | 7702.5 | 225.8 | 98.33% | 100.0% |

## Tier 3 · Warm pdxh tasks

The unmodified client starts from a primed prefix. Only then is a fresh workspace populated with the private file that contains the answer. Completion requires the correct value and source line, one successful audited read and an unchanged workspace. Cache fractions aggregate all turns. Time and energy include failed attempts and exclude priming and inter-request cooldowns. Tasks/hour extrapolates **three short tasks** per cell. A longer run would be needed to estimate sustained capacity. A requirement to read exactly one file penalizes redundant tool use.

| GPU | Context | Runtime | Completed | Tasks/h | J/completed | Cache | TTFT ms | Tool | Sandbox |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gfx1030 | 32K | PDX 0.9.4 | 3/3 | 2831 | 332.1 | 98.14% | 574 | 100.0% | 100.0% |
| gfx1030 | 32K | Q4_K_S | 2/3 | 6148 | 116.7 | 99.87% | 89 | 66.7% | 66.7% |
| gfx1030 | 32K | IQ3_M | 1/3 | 3295 | 218.8 | 99.92% | 45 | 33.3% | 33.3% |
| gfx1030 | 64K | PDX 0.9.4 | 3/3 | 2315 | 412.0 | 99.22% | 687 | 100.0% | 100.0% |
| gfx1030 | 64K | Q4_K_S | 3/3 | 6189 | 127.7 | 99.92% | 105 | 100.0% | 100.0% |
| gfx1030 | 64K | IQ3_M | 1/3 | 2866 | 255.8 | 99.96% | 55 | 33.3% | 33.3% |
| gfx1030 | 128K | PDX 0.9.4 | 3/3 | 2117 | 448.0 | 99.76% | 686 | 100.0% | 100.0% |
| gfx1030 | 128K | Q4_K_S | 3/3 | 4618 | 178.3 | 99.96% | 135 | 100.0% | 100.0% |
| gfx1030 | 128K | IQ3_M | 1/3 | 1437 | 578.4 | 99.97% | 71 | 66.7% | 66.7% |
| sm_61 | 32K | PDX 0.9.4 | 3/3 | 900 | 481.4 | 98.14% | 1869 | 100.0% | 100.0% |

PDX completed 9/9 Radeon tasks, Q4_K_S 8/9 and IQ3_M 3/9. Replaying the partial tile costs time even with high cache-hit percentages. A useful follow-up is to separate the tail replay, request parsing, client startup and tool turnaround before trading away the canonical state guarantee. The matched trials do not independently identify which component dominates.

[Raw HTTP and agent trials](receipts/b/tiers23.json) · [Pinned controls](receipts/b/controls.json)
