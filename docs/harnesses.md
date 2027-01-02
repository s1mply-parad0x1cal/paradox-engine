# Coding clients with Paradox Engine

Use the exact model ID advertised by your loopback router. These examples use llama-swap on port 18080. Replace the example ID everywhere, including any auxiliary model. Keep local settings in a separate profile if you also use hosted providers.

```sh
export PDX_BASE=http://127.0.0.1:18080/v1
export PDX_MODEL=Qwen3.5-2B-pdx
export PARADOX_API_KEY=local-pdx
curl -fsS "$PDX_BASE/models"
```

The key is a dummy value for clients that require a credential. Keep the worker on loopback. In Workbench, select a model and client to copy its command. To supply model IDs independently of Pi, set `PARADOX_UI_MODELS` to a comma-separated list of decoder route IDs ending in `-pdx` before starting `paradox-ui --both`.

## Paradox Harness (`pdxh`)

`paradox-harness` (`pdxh`) is the first-party loopback coding client targeting `paradox-engine` over `/v1/chat/completions` on `http://127.0.0.1:18080/v1`.

- **Attribution** — Send `X-Paradox-Client: pdxh` (or `User-Agent: pdxh/<version>`) on `/v1/models` and `/v1/chat/completions` requests so turns attribute as `"pdxh"` in `/v1/paradox/state`, `/v1/paradox/events`, and Workbench instead of generic `"http"`.
- **Context sizing and usage** — Read `context_length` / `max_model_len` from `GET /v1/models` (or match the worker's `--ctx-size` when routing through a proxy that omits limits). Send `"stream_options":{"include_usage":true}` and `enable_thinking` to receive `cached_tokens` and `reasoning_tokens` in stream usage telemetry.
- **Queue and cold loads** — The worker serves one active turn per slot. Back off and retry with jitter on HTTP `429` (`queue_full`) and HTTP `503` (`{"status":"loading"}` during cold model load) instead of failing the turn immediately.

```sh
PDXH_ENGINE_PORT=18080 pdxh chat "$PDX_MODEL"
PDXH_ENGINE_PORT=18080 pdxh headless --json --max-turns 4 "$PDX_MODEL" 'Read README.md and cite its first heading.'
```

Workbench copies the command for the selected route. Run it from the intended project. Older clients that identify only as `blood` appear as generic HTTP unless a trusted local adapter supplies the client tag.

## Qwen3.5-9B context

Choose the worker limit first. Set the same value in your client. A router command that already contains `--ctx-size 32768` keeps that limit after an upgrade.

| Worker option | Tokens available for prompt and generation | Intended use |
|---|---:|---|
| `--ctx-size 131072` | 131,072 | 16 GiB tier, long tool traces |
| `--ctx-size 65536` | 65,536 | 8 GiB tier, Hermes with a large tool inventory |
| `--ctx-size 32768` | 32,768 | Low VRAM or concurrent workloads |

The optional `qwen35_9b_context` profile field accepts one of those token counts. It can lower the automatic default for an architecture. An explicit size overrides the profile and still has to pass the VRAM reserve check. Restart the worker to resize its arena.

Use `Qwen3.5-9B-pdx` if that is the ID on your router. On the worker, check `context_length` and `max_model_len` from `/v1/models` and `max_ctx` from `/v1/paradox/state`. Some routers return their own model list. Set Pi’s `contextWindow`, Codex CLI’s `model_context_window` and Hermes’s `context_length` explicitly when the router omits the limit.

## Qwen4-35B-A3B runtime and speculation options

`.pdx` v2 sparse-MoE QSA workers (`Qwen4-35B-A3B`) size their arena dynamically at startup (`--ctx-size` from `4096` through `262144`, default `65536`) subject to `--vram-reserve-mib`:

| Worker option | Values | Default & behavior |
|---|---|---|
| `--qsa-kpool` | `bf16` \| `fp32` | `bf16` halves QSA sparse-indexer pool memory; `fp32` retains the full-precision reference path |
| `--kv-quant` | `fp16` \| `q8` \| `q4` | `q8` (`544 B/row`); `q4` (`288 B/row`) fits `131072` tokens on `16 GiB` GPUs alongside a `768 MiB` reserve floor; `fp16` (`1024 B/row`) provides a reference path |
| `--mtp-ring` | `full` \| `8k` \| `16k` \| `32k` \| `64k` | `full` matches `--ctx-size`; bounded values cap only the MTP draft QSA ring without truncating target-model history |
| `--weight-cache-policy` | `auto` \| `temporal` \| `slc` \| `glc-slc` \| `mall-noalloc` | `auto` selects scalar-SRD `mall-noalloc` on `gfx1030` to avoid `128 MiB` Infinity Cache pollution and `temporal` on other targets |
| `--spec-mode` | `off` \| `fixed` \| `adaptive` | `--serve` defaults to `adaptive` on `.pdx` v2 QSA models (`--spec-max-k 8`, advertising `MTP_ADAPTIVE` in `/v1/paradox/state`); CLI `generate ... hot` remains fixed `K=6` unless `--spec-mode adaptive` is passed |
| `--spec-k` / `--spec-max-k` | `0..8` | `--spec-k` pins fixed draft depth; `--spec-max-k` bounds adaptive depth selection |

Per-request `"speculative_mode": "off" | "fixed" | "adaptive"` and `"speculative_k": 0..8` on `/v1/chat/completions` and `/v1/responses` override the worker default for a single turn without restarting the worker.

## Pi

Add this provider to `~/.pi/agent/models.json`. Launch with `pi --model "llama-local/$PDX_MODEL"`. Set the context window to the worker's configured limit.

```json
{
  "providers": {
    "llama-local": {
      "baseUrl": "http://127.0.0.1:18080/v1",
      "api": "openai-completions",
      "apiKey": "local-pdx",
      "headers": {"X-Paradox-Client": "pi"},
      "models": [{"id": "Qwen3.5-2B-pdx", "contextWindow": 65536, "maxTokens": 4096, "reasoning": false, "input": ["text"]}]
    }
  }
}
```

## Codex CLI

Use this dedicated `~/.codex/config.toml` profile with `codex exec -m "$PDX_MODEL" "Summarize this project"`. Keep parallel agents and hosted tools disabled for the single local worker.

```toml
model_provider = "paradox"
model = "Qwen3.5-2B-pdx"
model_reasoning_effort = "none"
web_search = "disabled"

[features]
multi_agent_v2 = false
apps = false
plugins = false
goals = false
default_mode_request_user_input = false
enable_request_compression = false

[agents]
enabled = false

[model_providers.paradox]
name = "Paradox"
base_url = "http://127.0.0.1:18080/v1"
wire_api = "responses"
env_key = "PARADOX_API_KEY"
http_headers = { "X-Paradox-Client" = "codex" }
request_max_retries = 0
stream_max_retries = 0
```

Older builds use `[features]` with `multi_agent = false`. The tested CLI deprecates that spelling and ignores `features.skills`. For a quick tool check, put a known word in `demo.txt` inside a disposable directory and ask Codex to call `exec_command` with only `cmd` set to `cat demo.txt`. Check that the answer contains the word. An HTTP 200 alone cannot tell you whether the client accepted the generated arguments.

Codex CLI 0.179.0-alpha.5.1 advertises the interactive `message_user.request_user_input` namespace even in headless mode. The adapter omits that exact singleton from the functions offered to the model. Other namespaces and hosted search are unsupported. Use function tools with JSON arguments. Treat tool arguments and model-generated structured output as untrusted and validate them before use.

## OpenCode

Merge the [custom provider](https://opencode.ai/docs/providers/) into `opencode.jsonc`. Run `opencode -m "paradox/$PDX_MODEL"`. The small model ID keeps background title generation on the same worker.

```json
{
  "provider": {
    "paradox": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Paradox",
      "options": {
        "baseURL": "http://127.0.0.1:18080/v1",
        "apiKey": "{env:PARADOX_API_KEY}",
        "headers": {"X-Paradox-Client": "opencode"}
      },
      "models": {"Qwen3.5-2B-pdx": {"name": "Local Qwen", "limit": {"context": 65536, "output": 4096}}}
    }
  },
  "small_model": "paradox/Qwen3.5-2B-pdx"
}
```

## FreeHand

Use the [OpenAI Chat provider](https://github.com/microsoft/FreeHand/blob/main/docs/usage.md). FreeHand can execute shell commands and rewrite its transcript. Use an isolated disposable working directory or a container with only the intended project mounted. A container has its own loopback device. Provide a restricted relay to the router without exposing the worker publicly.

```sh
freehand --provider openai-chat --api-base "$PDX_BASE" --api-key-env PARADOX_API_KEY \
  --model "$PDX_MODEL" -p "Check the test fixture"
```

## Hermes Agent

Set `OPENAI_BASE_URL` to `$PDX_BASE` for this session. In `~/.hermes/config.yaml`, use the same model for the primary request and the curator. Choose a worker with at least 64,000 tokens for larger tool inventories.

```yaml
model:
  provider: custom
  default: Qwen3.5-2B-pdx
  base_url: http://127.0.0.1:18080/v1
  context_length: 65536
  default_headers:
    X-Paradox-Client: hermes
auxiliary:
  curator:
    provider: custom
    model: Qwen3.5-2B-pdx
    base_url: http://127.0.0.1:18080/v1
    api_key: local-pdx
```

```sh
OPENAI_BASE_URL="$PDX_BASE" OPENAI_API_KEY="$PARADOX_API_KEY" \
  hermes chat --provider custom --model "$PDX_MODEL" -q "Check the fixture"
```

## Cline CLI, Aider and Goose

Configure [Cline CLI](https://github.com/cline/cline/blob/main/docs/cli/cli-reference.mdx) in a local profile. The auth command saves provider settings. Use `--thinking low` or `--thinking high` to request different effort levels where supported.

```sh
cline auth -p openai -b "$PDX_BASE" -k "$PARADOX_API_KEY" -m "$PDX_MODEL"
cline --provider openai --model "$PDX_MODEL" --thinking low
```

Use [Aider's OpenAI-compatible model prefix](https://aider.chat/docs/llms/openai-compat.html) and [Goose's OpenAI host](https://goose-docs.ai/docs/getting-started/providers/). Goose adds its own endpoint path.

```sh
aider --model "openai/$PDX_MODEL" --openai-api-base "$PDX_BASE" --openai-api-key "$PARADOX_API_KEY"
OPENAI_API_KEY="$PARADOX_API_KEY" OPENAI_HOST=http://127.0.0.1:18080 \
  GOOSE_PROVIDER=openai GOOSE_MODEL="$PDX_MODEL" goose session
```

## Source-verified retrieval

Use this opt-in extension when the caller holds the original records and knows their IDs. Omit `retrieval` for ordinary generation. Put the source alone in one user message or a Responses string `input`. Each nonblank line is a JSON object with a string `id`, a `KEY id = value` pair, or a `src/id.py | def name(...):` or `src/id.cpp | name(...);` signature.

```sh
printf '%s\n' '{"result":{"station":"BAY"},"id":"R1"}' 'KEY R2 = blue' |
  tools/paradox-retrieve --model Qwen3.5-9B-pdx --id R1 --id R2 -
```

Add `--responses` to use Responses or `--mode copy` to check model copies. Exit 2 signals partial coverage. In the SDK, pass the following object as `extra_body` with a non-thinking request at temperature zero.

```json
{"retrieval":{"mode":"lookup","ids":["R1","R2"],"field":"auto"}}
```

- **Lookup** indexes the supplied records directly. The automatic selector reads `result.station` from JSON, the value after `=`, or the signature after `|`. Use `--field` or `field` for a dotted scalar JSON path, `key` or `signature`. Duplicate IDs are ambiguous. Duplicate JSON keys or malformed records invalidate the request.
- **Copy** requires Qwen3.5-9B. It runs greedy single-ID queries with an immutable prefix checkpoint and stops at the first complete line or EOS. Each copy gets up to 128 generated tokens within the shared output budget. A wrong line, incomplete generation or unmatched byte causes abstention. Long lists can be expensive. Token usage sums the branches, including cached tokens.
- **Limits** include 32 distinct IDs of at most 64 ASCII letters, digits, dots, dashes or underscores each, 8,192 bytes per line and 2,048 bytes per value. Supply one self-contained input without tools, history references or custom stops.
- **Results** include a `retrieval` object with `source_sha256`, `verified`, `rejected_unverified`, `cached_tokens` and ordered `items`. Only entries with `status="verified"` and `source_verified=true` carry values. `[start,end)` selects the line without its terminator in the decoded source's UTF-8 bytes. Other statuses are `unverified`, `not_found`, `field_not_found` and `ambiguous`. Read the terminal event for streaming metadata. Verification establishes correspondence to the user's source. It cannot validate the truth of that source.

## Routing, history and evidence

- The llama-swap model list describes routes. Query `GET /upstream/{model}/v1/models` for worker capabilities and `GET /upstream/{model}/v1/paradox/state` for queue depth, attribution and cache counts. This can load the model. The worker uses an allowlist for client labels. Set `X-Paradox-Client` explicitly for reliable attribution.
- Chat streams include cache and reasoning counts when you send `"stream_options":{"include_usage":true}`. Responses streams report usage on their terminal event. Concurrent turns queue on a single worker. Back off on HTTP 429.
- Responses history is volatile, limited to 16 entries and 4 MiB shared by the worker. Use `store:false` and replay the full input for stateless clients. On HTTP 400 with `previous_response_not_found`, resend history. To delete one entry through llama-swap v284, use `DELETE /upstream/{model}/v1/responses/{id}`. The direct worker accepts `DELETE /v1/responses/{id}`.
- The qualification matrix distinguishes installed CLI runs for Pi, Codex and Hermes from HTTP fixtures for OpenCode, FreeHand, Cline, Aider and Goose. Fixtures check protocol behavior only. The Codex chaining and Hermes overlap tests supplement their CLI requests with explicit wire cases.
