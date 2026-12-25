# Gemma 4 12B IT populated-context replay

RX 6900 XT at −50 mV. The 512-token measurement starts at depth minus 584 populated
tokens and ends with the first output. Decode covers the next 64 outputs. Both engines
repeat the same panel IDs. The initial fill and cooldown are excluded. Output hashes
cover 65 IDs and are compared within each engine across all modes and rotations.
This test measures performance on one continuation per depth. It does not assess long-context comprehension.

The timed PDX interval uses native timers with async dispatch and coexist disabled. The
untimed PDX fill uses coexist. Q4_K_M uses llama-server with one slot, flash attention,
Q8_0 KV and a Q8_0 MTP assistant for K4. Its primary times include loopback HTTP,
prompt submission and SSE through the first token, then SSE through the stop event.
The server-only rates isolate that boundary difference. Neither side removes pauses.
The setup pause threshold is 74°C, the measured threshold is 93°C and resumption requires ≤55°C.
The final pre-window junction sample must be ≤45°C. A threshold hit counts a timed
phase whose sampled junction reached the pause threshold. Energy integrates board power
in each phase without idle subtraction and excludes any inter-phase gap. Memory reports
the maximum sampled process usage and maximum within-phase GTT span, not a leak estimate.

45 trials. 3 rotations per cell. Timed threshold 93°C. Within-engine token agreement across all modes and rotations 6/6.

## Median rates, turnaround and board energy

| Depth | Mode | pp512 tok/s | tg64 tok/s | 512 + 64 s | PP J/tok | TG J/tok | J total | VRAM MiB | GTT MiB | GTT span B | Hits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | PDX K0 | 539.09 | 32.37 | 2.927 | 0.462 | 6.100 | 626.91 | 9271.73 | 10.07 | 0 | 0 |
| 32K | PDX K4 | 539.37 | 85.13 | 1.701 | 0.462 | 2.456 | 393.61 | 9271.93 | 10.07 | 0 | 0 |
| 32K | PDX auto | 538.90 | 67.37 | 1.900 | 0.462 | 3.056 | 432.15 | 9271.91 | 10.07 | 0 | 0 |
| 32K | GGUF K0 | 644.90 | 41.56 | 2.334 | 0.355 | 5.086 | 506.65 | 7791.14 | 11.07 | 0 | 0 |
| 32K | GGUF K4 | 645.23 | 98.61 | 1.442 | 0.354 | 2.357 | 332.26 | 8375.37 | 12.08 | 0 | 0 |
| 64K | PDX K0 | 354.05 | 30.54 | 3.544 | 0.716 | 6.584 | 788.65 | 9407.73 | 10.07 | 0 | 0 |
| 64K | PDX K4 | 354.17 | 60.53 | 2.504 | 0.716 | 3.622 | 598.38 | 9407.93 | 10.07 | 0 | 0 |
| 64K | PDX auto | 353.63 | 59.59 | 2.522 | 0.717 | 3.581 | 595.98 | 9407.91 | 10.07 | 0 | 0 |
| 64K | GGUF K0 | 478.09 | 34.19 | 2.945 | 0.489 | 5.986 | 633.53 | 8159.02 | 11.07 | 0 | 0 |
| 64K | GGUF K4 | 477.61 | 70.76 | 1.974 | 0.489 | 3.059 | 445.93 | 8839.23 | 12.08 | 0 | 0 |
| 128K | PDX K0 | 186.38 | 27.43 | 5.080 | 1.317 | 7.535 | 1154.30 | 9679.73 | 10.07 | 0 | 0 |
| 128K | PDX K4 | 185.97 | 42.61 | 4.255 | 1.321 | 5.451 | 1025.44 | 9679.93 | 10.07 | 0 | 0 |
| 128K | PDX auto | 186.35 | 48.87 | 4.058 | 1.316 | 4.602 | 968.38 | 9679.91 | 10.07 | 0 | 0 |
| 128K | GGUF K0 | 316.19 | 25.86 | 4.092 | 0.757 | 7.724 | 881.80 | 8894.83 | 11.07 | 0 | 0 |
| 128K | GGUF K4 | 317.63 | 37.08 | 3.336 | 0.754 | 5.427 | 733.07 | 9767.01 | 12.08 | 0 | 0 |

## Paired ratios

Values above 1 favor PDX. Each entry is the median of rotation-matched ratios.
Turnaround includes the number of PDX wins. The last column uses llama.cpp server timers for comparison.

| Depth | PDX vs GGUF | PP | TG | Turnaround | J total | PP / TG vs server |
|---:|---|---:|---:|---:|---:|---:|
| 32K | PDX K0 vs GGUF K0 | 0.836 | 0.779 | 0.798 (0/3) | 0.808 | 0.830 / 0.778 |
| 32K | PDX K4 vs GGUF K4 | 0.836 | 0.865 | 0.848 (0/3) | 0.844 | 0.830 / 0.863 |
| 32K | PDX auto vs GGUF K4 | 0.835 | 0.683 | 0.759 (0/3) | 0.769 | 0.829 / 0.682 |
| 64K | PDX K0 vs GGUF K0 | 0.741 | 0.893 | 0.831 (0/3) | 0.803 | 0.733 / 0.891 |
| 64K | PDX K4 vs GGUF K4 | 0.741 | 0.854 | 0.788 (0/3) | 0.745 | 0.733 / 0.852 |
| 64K | PDX auto vs GGUF K4 | 0.740 | 0.839 | 0.782 (0/3) | 0.748 | 0.732 / 0.836 |
| 128K | PDX K0 vs GGUF K0 | 0.589 | 1.061 | 0.806 (0/3) | 0.764 | 0.581 / 1.059 |
| 128K | PDX K4 vs GGUF K4 | 0.586 | 1.148 | 0.784 (0/3) | 0.716 | 0.577 / 1.144 |
| 128K | PDX auto vs GGUF K4 | 0.587 | 1.319 | 0.823 (0/3) | 0.757 | 0.578 / 1.315 |

## Historical v0.9.1-era diagnostic and current medians

These single diagnostic samples used blocking HIP launches and PDX coexist with a
fixed 256K arena. The PDX binary was an isolated V9-P2 rerun during the v0.9.1 comparison.
It shared a prefill across modes and consumed a panel root for decode. The original
run failed flat memory at 4K K4 only (+204,800 B). The warm repeat passed and all
three depths below had flat sampled VRAM and GTT. Historical GGUF used server timers,
a one-token-shifted prefill and cache boundary, and tighter pacing at 128K after two
thermal stops. Its 128K graph-disable request did not establish graph behavior.
Protocol changes preclude attributing the observed differences to kernels alone.

Rates in tok/s, ordered greedy / K4. The current GGUF column uses server timings.

| Depth | Engine | Old PP | Current PP | Old TG | Current TG |
|---:|---|---:|---:|---:|---:|
| 32K | PDX | 122.78 shared | 539.09 / 539.37 | 18.17 / 59.65 | 32.37 / 85.13 |
| 32K | GGUF | 290.79 / 312.27 | 650.01 / 650.13 | 37.53 / 56.21 | 41.61 / 98.84 |
| 64K | PDX | 69.70 shared | 354.05 / 354.17 | 17.47 / 35.30 | 30.54 / 60.53 |
| 64K | GGUF | 210.67 / 212.06 | 483.42 / 483.03 | 31.62 / 43.32 | 34.25 / 71.00 |
| 128K | PDX | 33.77 shared | 186.38 / 185.97 | 15.41 / 16.30 | 27.43 / 42.61 |
| 128K | GGUF | 111.14 / 110.91 | 320.86 / 322.30 | 16.64 / 15.29 | 25.93 / 37.20 |
