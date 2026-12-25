# Qwen3.5-9B populated-context replay

RX 6900 XT after PTM7950 installation, stock 281 W and 0 mV offset. Three rotated
repeats at each depth, using the same repeated P0 input IDs in each engine. The timed
512-token extension starts at capacity minus 584 populated tokens and includes delivery
of the first output. Decode covers 64 further outputs. The output digest covers 65 IDs
and is compared within each engine across both draft settings and all three repeats.
The replay measures speed on one continuation per depth. Retrieval has a separate gate.

PDX uses native timers, async launches, graph decode and the hot draft head at K6.
Only its untimed fill uses coexist. Both GGUF controls use llama-server with a single
slot, flash attention, Q8_0 KV and the same tensor-verified Unsloth MTP assistant at K6.
The primary rate table uses each engine's own timers. The client comparison includes
loopback submission and SSE delivery for llama.cpp, versus native PDX. The clock for
the latter includes the gap between phases. No rate includes initial population or
pre-window cooldown. Energy integrates sampled board power over the two phases
without idle subtraction. HTTP overhead is included in GGUF energy and turnaround.

Timing starts with a junction sample ≤45°C. The setup and measured pause thresholds
are 74°C and 93°C. Runs resume at ≤55°C and abort at 100°C. Timed pauses count toward
latency and energy. Peak memory covers sampled process residency during both measured
phases. The GTT span reports the largest change within one phase. The maximum junction
temperature across whole runs, including fill, appears alongside the timed maximum.

54 trials. Within-engine agreement 9/9 engine-depth pairs.

## Radeon median rates and energy

| Depth | Engine | K | PP tok/s | TG tok/s | HTTP PP / TG | 512 + 64 s | PP J/tok | TG J/tok | Total J |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | PDX | 0 | 1309.26 | 70.36 | — | 1.300 | 0.183 | 3.892 | 342.63 |
| 32K | PDX | 6 | 1302.28 | 198.25 | — | 0.716 | 0.183 | 1.378 | 182.01 |
| 32K | Q4_K_S | 0 | 1110.52 | 68.30 | 1095.76 / 68.15 | 1.406 | 0.215 | 3.857 | 357.02 |
| 32K | Q4_K_S | 6 | 1041.28 | 122.13 | 1028.78 / 121.69 | 1.024 | 0.231 | 2.282 | 264.48 |
| 32K | IQ3_M | 0 | 1245.24 | 76.67 | 1227.19 / 76.48 | 1.254 | 0.189 | 3.523 | 322.40 |
| 32K | IQ3_M | 6 | 1160.42 | 125.84 | 1144.57 / 125.38 | 0.958 | 0.206 | 2.198 | 245.99 |
| 64K | PDX | 0 | 964.72 | 64.63 | — | 1.521 | 0.258 | 4.260 | 404.54 |
| 64K | PDX | 6 | 960.79 | 140.59 | — | 0.988 | 0.259 | 1.982 | 259.34 |
| 64K | Q4_K_S | 0 | 842.69 | 61.20 | 826.69 / 60.97 | 1.669 | 0.294 | 4.450 | 435.48 |
| 64K | Q4_K_S | 6 | 779.19 | 127.08 | 765.51 / 126.17 | 1.176 | 0.320 | 2.190 | 304.17 |
| 64K | IQ3_M | 0 | 916.98 | 68.03 | 898.40 / 67.76 | 1.514 | 0.268 | 4.116 | 400.76 |
| 64K | IQ3_M | 6 | 844.18 | 136.49 | 827.72 / 135.36 | 1.091 | 0.294 | 2.026 | 280.25 |
| 128K | PDX | 0 | 629.44 | 55.78 | — | 1.961 | 0.409 | 5.023 | 530.88 |
| 128K | PDX | 6 | 627.85 | 137.32 | — | 1.282 | 0.410 | 2.040 | 340.56 |
| 128K | Q4_K_S | 0 | 566.49 | 50.49 | 552.76 / 50.21 | 2.201 | 0.454 | 5.581 | 589.53 |
| 128K | Q4_K_S | 6 | 516.16 | 82.61 | 504.42 / 81.89 | 1.797 | 0.501 | 3.352 | 470.75 |
| 128K | IQ3_M | 0 | 598.86 | 54.87 | 583.47 / 54.56 | 2.051 | 0.428 | 5.136 | 547.79 |
| 128K | IQ3_M | 6 | 542.33 | 87.24 | 529.70 / 86.50 | 1.707 | 0.475 | 3.170 | 445.76 |

## Radeon memory and thermals

| Depth | Engine | K | VRAM GiB | GTT GiB | GTT span B | Start max °C | Timed max °C | Run max °C | Paced phases |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | PDX | 0 | 4.960 | 0.0098 | 0 | 44.0 | 71.0 | 78.0 | 0/6 |
| 32K | PDX | 6 | 4.960 | 0.0098 | 0 | 44.0 | 71.0 | 77.0 | 0/6 |
| 32K | Q4_K_S | 0 | 5.519 | 0.0108 | 0 | 45.0 | 71.0 | 79.0 | 0/6 |
| 32K | Q4_K_S | 6 | 6.742 | 0.0118 | 1056768 | 45.0 | 72.0 | 81.0 | 0/6 |
| 32K | IQ3_M | 0 | 4.730 | 0.0108 | 0 | 45.0 | 70.0 | 79.0 | 0/6 |
| 32K | IQ3_M | 6 | 5.953 | 0.0118 | 1056768 | 45.0 | 71.0 | 80.0 | 0/6 |
| 64K | PDX | 0 | 5.618 | 0.0098 | 0 | 44.0 | 72.0 | 78.0 | 0/6 |
| 64K | PDX | 6 | 5.618 | 0.0098 | 0 | 44.0 | 72.0 | 78.0 | 0/6 |
| 64K | Q4_K_S | 0 | 6.205 | 0.0108 | 0 | 44.0 | 72.0 | 81.0 | 0/6 |
| 64K | Q4_K_S | 6 | 7.564 | 0.0118 | 1056768 | 44.0 | 73.0 | 81.0 | 0/6 |
| 64K | IQ3_M | 0 | 5.416 | 0.0108 | 0 | 44.0 | 71.0 | 81.0 | 0/6 |
| 64K | IQ3_M | 6 | 6.777 | 0.0118 | 1056768 | 45.0 | 73.0 | 81.0 | 0/6 |
| 128K | PDX | 0 | 6.946 | 0.0098 | 0 | 44.0 | 74.0 | 79.0 | 0/6 |
| 128K | PDX | 6 | 6.947 | 0.0098 | 0 | 44.0 | 74.0 | 79.0 | 0/6 |
| 128K | Q4_K_S | 0 | 7.578 | 0.0108 | 0 | 45.0 | 73.0 | 81.0 | 0/6 |
| 128K | Q4_K_S | 6 | 9.250 | 0.0118 | 1056768 | 44.0 | 75.0 | 81.0 | 0/6 |
| 128K | IQ3_M | 0 | 6.789 | 0.0108 | 0 | 45.0 | 73.0 | 82.0 | 0/6 |
| 128K | IQ3_M | 6 | 8.462 | 0.0118 | 1056768 | 44.0 | 74.0 | 81.0 | 0/6 |

## Radeon paired ratios

Medians of paired comparisons, with ratios above 1 favoring PDX. PP and TG use server timers for GGUF.
Turnaround counts PDX wins across the three client comparisons.

| Depth | PDX vs | K | PP | TG | Turnaround | Total energy |
|---:|---|---:|---:|---:|---:|---:|
| 32K | Q4_K_S | 0 | 1.179 | 1.030 | 1.082 (3/3) | 1.041 |
| 32K | Q4_K_S | 6 | 1.250 | 1.622 | 1.429 (3/3) | 1.452 |
| 32K | IQ3_M | 0 | 1.051 | 0.918 | 0.964 (0/3) | 0.945 |
| 32K | IQ3_M | 6 | 1.123 | 1.574 | 1.337 (3/3) | 1.352 |
| 64K | Q4_K_S | 0 | 1.145 | 1.056 | 1.097 (3/3) | 1.074 |
| 64K | Q4_K_S | 6 | 1.233 | 1.106 | 1.190 (3/3) | 1.172 |
| 64K | IQ3_M | 0 | 1.052 | 0.950 | 0.996 (0/3) | 0.991 |
| 64K | IQ3_M | 6 | 1.138 | 1.030 | 1.104 (3/3) | 1.080 |
| 128K | Q4_K_S | 0 | 1.112 | 1.105 | 1.123 (3/3) | 1.112 |
| 128K | Q4_K_S | 6 | 1.216 | 1.661 | 1.401 (3/3) | 1.382 |
| 128K | IQ3_M | 0 | 1.050 | 1.017 | 1.045 (3/3) | 1.031 |
| 128K | IQ3_M | 6 | 1.158 | 1.576 | 1.332 (3/3) | 1.309 |

## GTX 1070 FE anchors

One populated packaged-binary sample per setting. Memory and temperature maxima cover the full process.

| Depth | K | PP tok/s | TG tok/s | PP J/tok | TG J/tok | Peak VRAM GiB | Free min MiB | Peak °C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 0 | 402.24 | 27.25 | 0.307 | 5.111 | 4.920 | 3061.6 | 70 |
| 32K | 6 | 398.70 | 60.97 | 0.309 | 2.019 | 4.920 | 3061.6 | 70 |
| 64K | 0 | 293.76 | 24.95 | 0.407 | 5.696 | 5.578 | 2387.6 | 77 |
| 64K | 6 | 293.22 | 42.98 | 0.407 | 2.888 | 5.578 | 2387.6 | 77 |
| 128K | 0 | 193.20 | 21.56 | 0.614 | 6.558 | 6.906 | 1027.6 | 79 |
| 128K | 6 | 193.92 | 38.49 | 0.637 | 3.199 | 6.906 | 1027.6 | 79 |
