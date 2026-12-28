# Qwen3.5-9B and 128K structured retrieval

**Decision for v0.9.4.** Offer a source-verified operation when the caller can supply records and explicit IDs. Keep ordinary generation, weights, cache precision and reasoning defaults unchanged. If the caller knows the schema, use the deterministic lookup directly. When testing model selection, give each ID its own verbatim-copy request and check the answer against the original bytes before reading a field. Report omissions. Never substitute a plausible answer.

## What the study measured

Across roughly 52 hours, three local experiments separated record selection, field selection, presentation and arithmetic. In the 128K treatment, the prompt already occupied **122,880 of 131,072 tokens**. Synthetic registers placed passkeys, JSON stations and function signatures at 5%, 25%, 50%, 75% and 95% depth. PDX, Q4_K_S and IQ3_M saw the same target IDs. Requests used greedy decoding without speculation or thinking except in the explicitly budgeted thinking arm. Scoring kept the original exact string requirement. The diagnostic funnel counts evidence of the correct record, then field, then a match after relaxing a surface delimiter, then an exact answer. A non-unique dock number alone cannot identify a record.

These are controlled measurements on synthetic records. Multiple requests against one register share context and are correlated. The six fresh registers provide six independent seed groups. The results do not estimate success on arbitrary documents, and the two-hit difference between PDX and IQ3_M is too small to establish a ranking.

### Phase 1 · Wording and stability

On seeds 903–905 (45 targets), an explicit output schema changed strict hits from 8 to 8 on PDX, 21 to 12 on Q4_K_S and 15 to 5 on IQ3_M. It changed which errors occurred. We retained the original wording as the comparator.

### Phase 2 · Request size, order, depth and precision

PDX results on the same 45 targets at 128K follow.

| Requests | Record | Field | Normalized | Strict |
| --- | ---: | ---: | ---: | ---: |
| One mixed request | 17 | 8 | 8 | 8 |
| Three mixed requests | 19 | 10 | 9 | 9 |
| Three homogeneous requests | 23 | 20 | 19 | 16 |
| Fifteen independent requests | 31 | 26 | 22 | 22 |

All eight net gains for homogeneous requests came from seed 903. Across 4K, 32K, 64K, 96K and 128K registers, strict PDX mixed scores were 26, 4, 23, 15 and 8. The grouped scores were 43, 30, 20, 22 and 16. Variation with prompt structure makes a single context cliff an inadequate explanation.

With the same weights, FP32 attention, 16-bit KV and FP32 Gated DeltaNet together returned 8 mixed and 16 grouped hits, matching the production totals. A separate irregular suffix test reproduced 65 of 72 completions. The release test buffers input fragments until the next canonical tile or a semantic end. It reproduced 72 of 72 archived completions with both 75 + 9 + 7 + 421 and 256 + 256 delivery across six arithmetic controls, three registers and four suffixes. The [partition receipt](receipts/a/partitions.json) covers the diagnostic controls. Packaged runtime cache checks use the shipping arithmetic.

### Phase 3 · Fresh seeds 910–915

The first generated answer can steer subsequent format choices. Forcing a wrong uppercase answer increased downstream uppercase locks by 136 on PDX at 128K compared with a wrong answer of the expected shape. The interventions also changed token length. Field order also mattered. On unique dock records Q4_K_S returned the dock instead of the station 14 times in 30 when dock came first and zero times when station came first. Strict station hits rose from 5 to 19.

**Strict hits out of 90** on the original ordering for each method follow. Mixed requests ask for all 15 answers in one history. Solo requests fork from a shared 122,368-token prefix with independent answer histories and a larger total generation allowance.

| Engine | Mixed direct | Mixed copy | Mixed think | Solo direct | Solo copy | Solo think |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PDX | 28 | 23 | 16 | 36 | **68** | 5 |
| Q4_K_S | 34 | 31 | 11 | 13 | **61** | 21 |
| IQ3_M | 23 | 15 | 31 | 16 | **66** | 28 |

Solo copy beat solo direct on each fresh seed for all three engines. PDX recovered 22/30 passkeys, 27/30 stations and 19/30 signatures. Of 82 parseable PDX copies, only 68 matched the requested source line. Byte verification rejected all **14/14** false copies. Together with eight missing parses, this left 22 abstentions and zero accepted wrong values. A deterministic parser with direct access to these known-schema registers scored 90/90. That is a separate control. PDX required forced reasoning closure on all 96 budgeted calls (1,024 reasoning tokens followed by up to 1,024 visible tokens). The mixed IQ3_M improvement did not generalize across engines. No mandatory thinking or forced closure ships with this policy.

## Why the weights and the KV format stay fixed

The identifying-token margin is the gold logit minus the highest competing logit at the first distinguishing token after a gold prefix. Free greedy hits depend on all previous answers. The table compares fresh mixed margin changes in nats and free strict totals out of 90. BF16 donor costs are gross extra storage before reuse and exclude workspaces.

| Control | Added donor MiB | Δ margin | Mixed | Grouped |
| --- | ---: | ---: | ---: | ---: |
| Production PDX | 0 | 0 | 28 | 52 |
| FP32 GDN state | 0 | +0.02338 | 28 | 48 |
| Bypass trunk input Q8 | 0 | −0.02223 | 28 | 52 |
| BF16 Q/K/V/O | 896 | +0.21915 | 24 | 45 |
| BF16 GDN projections | 3,084 | −0.01071 | 37 | 47 |
| BF16 head + norm on raw input | 1,940.008 | +0.16645 | 28 | 55 |
| Both projection donors + raw head/norm | 5,920.008 | +0.39165 | 29 | 41 |
| Full BF16 reference | — | +0.61630 | — | — |

The full teacher was teacher-forced only. Its 4K dense cross-check preserved all 458 ranks, which does not establish bit equality at 128K. The Q/K/V/O donor missed the conditional 0.25-nat threshold and lost strict hits. The GDN donor traded a mixed gain for a grouped loss. Donor effects interact, and the remaining difference includes untested layers and arithmetic. These numbers do not justify a weight rebuild, larger KV cache or activation-precision change.

## Evidence chain

The raw registers and local execution logs stay outside the distribution. Each local archive has a separate report and checksum manifest. The Phase 3 digest beginning with `55f624` identifies the ZIP.

| Phase | File | SHA-256 |
| --- | --- | --- |
| 1 | `evidence.zip` | `0998f7a17281ddb5ca601576a7b6d5946c498274ca02117d992d7933e569527e` |
| 1 | `REPORT.md` | `c5703c423eed8b9e9e7351dc6c5a0489c6a40c3b64564dc8fb51b811bd9fd10d` |
| 1 | `SHA256SUMS` | `97e489ef9269b8d6687e0e47b41f126058bfc59af987d425a95bbb079f3f1724` |
| 2 | `evidence.zip` | `f27e62437924165f226c98e2071c85d326264f86e504f831e940881cb1734ad6` |
| 2 | `REPORT.md` | `b8cdfa9ee93d6c3edfadbb64392125c9cabbaba85b91462016f76fe0d91648a8` |
| 2 | `SHA256SUMS` | `3184c850ddf1de6be0a7ac49378a94f64533c7cd47efd91670d004aba228da17` |
| 3 | `evidence.zip` | `55f6241529cf1e4d3b4733a6190352794cb58104a7a130090f1fd28e02bb8e8f` |
| 3 | `REPORT.md` | `a39a8689c668c84d601877aeb809fc927f674738081d50b8064b1009e3cacf53` |
| 3 | `SHA256SUMS` | `3a47564d7b50ee206d690dc77ff1034f7a4b1d6ed80237809720eed8b29af963` |
