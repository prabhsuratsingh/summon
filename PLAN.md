# summon — Implementation Plan

An interactive Python CLI (managed with `uv`) that, in one workflow:

1. stores credentials (Vast.ai API key, SSH key, Hugging Face token),
2. lets the user search Hugging Face for a model,
3. picks a compatible serving engine (vLLM, SGLang, Ollama, llama.cpp),
4. lets the user pick a Vast.ai GPU offer that fits the model,
5. deploys the engine + model on that GPU,
6. opens a chat REPL against it, with message history, live cost and credit tracking, and readable math,
7. tears everything down safely.

**Name:** the command and package are `summon` (`summon deploy`, `summon chat`).
**Distribution:** not published to PyPI. Users install straight from the git repository with
`uv tool install git+<repo-url>` (upgrade: `uv tool upgrade summon`).

> Background reading: the companion doc "How LLM Serving & Inference Works" explains every concept used below
> (VRAM sizing, quantization, engines, OpenAI-compatible API, tunnels).

---

## 1. User experience

### 1.1 Commands

Running `summon` with no arguments opens an interactive main menu. Every menu item is also a direct subcommand for scripting.

| Command | What it does |
| --- | --- |
| `summon` | Main menu: Deploy new model / Chat with running deployment / Deployments / Credits / Settings / Quit |
| `summon init` | Credentials wizard (Vast key, SSH key, HF token); validates each one live |
| `summon deploy` | Full wizard: model search → engine → GPU → confirm cost → deploy → chat |
| `summon chat [NAME]` | Open the REPL against a running deployment (reopens the tunnel if needed) |
| `summon ls` | List deployments: model, engine, GPU, status, uptime, $/hr, cost so far |
| `summon status NAME` | Detailed status, download progress, last log lines |
| `summon logs NAME [-f]` | Stream engine logs from the instance |
| `summon destroy NAME` | Destroy instance (confirm), stop billing |
| `summon credits` | Vast balance, current burn rate, estimated hours left |
| `summon history [list/show/export/delete]` | Saved conversations |
| `summon models search QUERY` | Non-interactive HF search (table output) |
| `summon gpus search --vram 24` | Non-interactive Vast offer search |
| `summon config [get/set]` | Defaults (budget cap, idle timeout, default engine...) |

### 1.2 The deploy wizard, screen by screen

```
Step 1/4  Model
  Search: qwen 7b instruct▌
  ┌───────────────────────────────────────┬────────┬────────┬───────────┬────────┐
  │ Repo                                  │ Params │ Format │ Downloads │ Gated  │
  │ Qwen/Qwen2.5-7B-Instruct              │ 7.6B   │ BF16   │ 2.1M      │ no     │
  │ Qwen/Qwen2.5-7B-Instruct-AWQ          │ 7.6B   │ AWQ 4b │ 310k      │ no     │
  │ bartowski/Qwen2.5-7B-Instruct-GGUF    │ 7.6B   │ GGUF   │ 95k       │ no     │
  └───────────────────────────────────────┴────────┴────────┴───────────┴────────┘
  (GGUF repo → then pick a file: Q4_K_M 4.7 GB / Q5_K_M 5.4 GB / Q8_0 8.1 GB)

Step 2/4  Engine
  > vLLM     (recommended for safetensors, API key auth)
    SGLang   (fastest for multi-turn chat)
  Context length: 16384   ← default chosen by sizing; editable

Step 3/4  GPU    needs ≥ 22 GB VRAM, ≥ 45 GB disk
  ┌───┬───────────┬──────┬────────┬────────┬────────┬─────────┐
  │ # │ GPU       │ VRAM │ $/hr   │ Reliab │ Down   │ Region  │
  │ 1 │ 1x 4090   │ 24GB │ (live) │ 0.995  │ 2.1 Gb │ US      │
  │ 2 │ 1x L40S   │ 48GB │ (live) │ 0.991  │ 1.0 Gb │ EU      │
  └───┴───────────┴──────┴────────┴────────┴────────┴─────────┘

Step 4/4  Confirm
  Qwen2.5-7B-Instruct · vLLM · 1x 4090 · $X.XX/hr · balance $Y (≈ N hours)
  Auto-destroy after 30 min idle: yes     Proceed? [y/N]

Deploying…  ✓ instance created  ✓ image pulled  ◐ downloading weights 41%  ○ loading  ○ ready
```

### 1.3 Chat REPL

- Streaming output rendered as Markdown (Rich `Live`); when a reply finishes, it is redrawn once with LaTeX math converted to Unicode (see 4.9).
- Status bar (prompt_toolkit bottom toolbar): `model · engine · GPU · 42 tok/s · ctx 3.1k/16k · session $0.27 · balance $18.40`.
- Slash commands: `/help /new /system <text> /temp <x> /max <n> /math unicode|raw /history /load <id> /save /export md|json /cost /model /logs /exit`.
- Multi-line input (Esc+Enter or `"""`), arrow-key input history, Ctrl+C cancels the current generation (not the app).
- On `/exit`: ask “Destroy the instance now? [Y/n]” (default yes unless `--keep`).

---

## 2. Tech stack

| Concern | Choice | Why |
| --- | --- | --- |
| Packaging / env | `uv` (`uv init --package`), `src/` layout, entry point `summon` | Fast, lockfile, `uv tool install .` for users |
| CLI framework | `typer` | Subcommands with type hints |
| Rich terminal output | `rich` | Tables, progress, Markdown, Live |
| Interactive prompts | `questionary` (select/confirm/autocomplete) + `prompt_toolkit` (chat REPL, toolbar) | Fuzzy search lists; real REPL features |
| HTTP | `httpx` (sync client; simple to reason about, polling uses short sleeps) | Vast REST API, health checks |
| Vast.ai | Thin own client over REST (`https://console.vast.ai/api/v0/`), optionally `vastai-sdk` for reference | Full control over query + error handling |
| Hugging Face | `huggingface_hub` (`HfApi`) | Search, model info, file list, token validation |
| Chat client | `openai` SDK with `base_url` | All engines speak OpenAI-compatible API |
| Math rendering | `flatlatex` (LaTeX math → Unicode), `pylatexenc` as fallback | Readable math in any terminal, no TeX install |
| Secrets | `keyring` (Windows Credential Manager / macOS Keychain), fallback to `0600` file | Never store tokens in plain config |
| Config / models | `pydantic` + `pydantic-settings`, TOML config | Validation, env overrides |
| Paths | `platformdirs` | Correct config/data dirs per OS |
| Local DB | `sqlite3` (stdlib) | Deployments, conversations, cost ledger |
| SSH | System `ssh` binary via `subprocess` (OpenSSH ships with Windows 10+); `paramiko` only for key generation if needed | Simplest reliable tunnel: `ssh -N -L` |
| Tests | `pytest`, `pytest-asyncio`, `respx` (mock httpx) | Offline unit tests |
| Lint / types | `ruff`, `mypy` (or `pyright`) | |

---

## 3. Architecture

```
src/summon/
├── __init__.py
├── __main__.py              # python -m summon
├── cli.py                   # Typer app, wires commands to services
├── ui/
│   ├── menus.py             # main menu, wizard steps (questionary)
│   ├── tables.py            # Rich renderers for models / offers / deployments
│   └── progress.py          # deploy progress view
├── core/
│   ├── config.py            # Settings (pydantic-settings), config.toml
│   ├── secrets.py           # keyring get/set/delete, validation hooks
│   ├── paths.py             # platformdirs
│   ├── db.py                # sqlite schema + migrations
│   └── errors.py            # typed exceptions → friendly messages
├── hub/
│   ├── search.py            # HfApi.list_models wrapper, filters
│   └── inspect.py           # model_info: params, format, gated, config.json, GGUF files
├── sizing.py                # VRAM + disk estimation, context-length suggestion
├── engines/
│   ├── base.py              # Engine protocol
│   ├── vllm.py
│   ├── sglang.py
│   ├── ollama.py
│   ├── llamacpp.py
│   └── registry.py          # compatible_engines(model) → ranked list
├── providers/
│   └── vast/
│       ├── client.py        # REST: offers, create, show, destroy, logs, user, ssh keys
│       ├── query.py         # build offer search query from requirements
│       └── models.py        # Offer, Instance pydantic models
├── deploy/
│   ├── orchestrator.py      # state machine (below)
│   ├── tunnel.py            # spawn/monitor/kill `ssh -N -L`
│   ├── health.py            # poll readiness endpoint
│   └── reconcile.py         # sync local DB with Vast instances on startup
├── chat/
│   ├── repl.py              # prompt_toolkit loop, slash commands
│   ├── session.py           # message list, token accounting, streaming call
│   ├── render.py            # Markdown + math rendering (math delimiter detection, Unicode conversion)
│   └── history.py           # persist/load/export conversations
└── billing.py               # balance, burn rate, per-deployment cost ledger, budget guard
tests/
```

### 3.1 Engine abstraction (the key extension point)

```python
class Engine(Protocol):
    name: str                      # "vllm"
    image: str                     # "vllm/vllm-openai:latest"
    port: int                      # 8000
    supports_formats: set[str]     # {"safetensors", "awq", "gptq", "fp8"}
    supports_api_key: bool

    def is_compatible(self, model: ModelInfo) -> Compat: ...       # ok / warn(reason) / no(reason)
    def onstart_script(self, spec: DeploySpec) -> str: ...         # bash run on the instance
    def env(self, spec: DeploySpec) -> dict[str, str]: ...         # HF_TOKEN, SERVER_API_KEY, ...
    def health_path(self) -> str: ...                              # "/health" or "/api/tags"
    def openai_base_path(self) -> str: ...                         # "/v1"
    def served_model_name(self, spec: DeploySpec) -> str: ...      # what to put in "model"
    def progress_from_log(self, line: str) -> Phase | None: ...    # map log lines → UI phases
```

Adding a new engine = one file + registry entry. Unit-test each engine's generated command.

Example `onstart_script` for vLLM (Vast runs it at container start in SSH mode, which replaces the image entrypoint):

```bash
#!/bin/bash
mkdir -p /workspace/logs
nohup vllm serve "$MODEL_ID" \
  --host 127.0.0.1 --port 8000 \
  --api-key "$SERVER_API_KEY" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size "$TP" \
  > /workspace/logs/engine.log 2>&1 &
```

Binding to `127.0.0.1` means the engine is reachable only through the SSH tunnel.

**Engines as built (Phase 7)** - images pinned after reading their registry configs:

| Engine | Image | Host CUDA | GPU | Port | Formats | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | `vllm/vllm-openai:v0.34.0` (~10 GB) | ≥ 13.0 | Ampere+ | 8000 | safetensors, AWQ, GPTQ, FP8, BNB, FP4 (Blackwell) | recommended for safetensors |
| SGLang | `lmsysorg/sglang:v0.5.23-runtime` (~14.5 GB) | ≥ 13.0 | Ampere+ | 30000 | safetensors, AWQ, GPTQ, FP8, FP4 | venv in `/opt/sglang/bin`; `--mem-fraction-static 0.85` |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda-b12826` (~2.6 GB) | ≥ 12.8 | Pascal+ | 8080 | GGUF (any quant, split files) | recommended for GGUF; downloads the exact file (`--hf-repo/--hf-file`), `--parallel 1` so the whole context is one conversation, `--jinja` chat template |
| Ollama | `ollama/ollama:0.40.19` (~3.4 GB) | ≥ 12.0 | Pascal+ | 11434 | GGUF, public, single file | pulls `hf.co/<repo>:<quant>`; no HF token (gated repos impossible), no API key (tunnel-only like all engines); model loaded at start with keep-alive -1 |

Every engine binds 127.0.0.1, reports its exit status through `/workspace/summon/exit_code`, and is chosen in the wizard with the recommendation first (`deploy.default_engine` preselects). GGUF quantization is picked in the model step (`--variant` for scripts; `--yes` takes Q4_K_M when present).

### 3.2 Deploy state machine

```
PLANNED → CREATING → BOOTING → PULLING_IMAGE → DOWNLOADING → LOADING → READY → (DESTROYING → DESTROYED)
                         ↘──────────────── FAILED (any step) ────────────────↗
```

- **CREATING**: `PUT /asks/{offer_id}/` with image, disk, env, onstart, `runtype: ssh`, label `summon:<deployment-id>`.
- **BOOTING / PULLING_IMAGE**: poll `GET /instances/{id}` (`actual_status`, `status_msg`) every 5 s.
- **DOWNLOADING / LOADING**: once SSH is up, tail `/workspace/logs/engine.log` over SSH; `progress_from_log` maps lines to phases.
- **READY**: tunnel open and `GET localhost:<port>/health` returns 200 and `/v1/models` lists the model.
- **Timeouts** per phase (e.g. 20 min image pull, 30 min download): on timeout or fatal log pattern (`CUDA out of memory`, `401 Client Error`, `not supported`), show the last 40 log lines and offer: retry / pick another GPU / destroy.
- **Ctrl+C during deploy**: ask “Destroy the instance? [Y/n]” — never leave orphaned paid instances silently.

Every transition is written to SQLite, so `summon ls` and a crashed session can resume.

### 3.3 Local data (SQLite)

```sql
deployments(id, name, model_id, model_file, engine, offer_id, instance_id, gpu_name, num_gpus,
            dph, ssh_host, ssh_port, local_port, server_api_key_ref, status, created_at,
            ready_at, destroyed_at, last_activity_at)
conversations(id, deployment_id, model_id, title, system_prompt, created_at, updated_at)
messages(id, conversation_id, role, content, prompt_tokens, completion_tokens, created_at)
cost_events(id, deployment_id, kind, amount_usd, at)        -- hourly snapshots + final
```

Conversations are tied to a model id, not an instance, so you can continue a chat on a new deployment of the same model.

---

## 4. Feature specs

### 4.1 Credentials (`summon init`)

| Credential | How obtained | Validation |
| --- | --- | --- |
| Vast API key | Paste from console.vast.ai → Account → API keys | `GET /users/current/` returns 200; show email + balance |
| SSH key | Detect `~/.ssh/id_ed25519(.pub)`; offer to generate a dedicated `~/.ssh/summon_ed25519` | Upload public key via Vast `POST /ssh/` if not already registered (list existing first) |
| HF token | Paste from huggingface.co/settings/tokens (read scope) | `HfApi().whoami(token)` |
| Server API key | Auto-generated per deployment (`secrets.token_urlsafe(32)`) | — |

Secrets go to `keyring` under service `summon`. Config file stores only non-secret defaults. Env vars `VAST_API_KEY`, `HF_TOKEN` override for CI.

### 4.2 Model search

- `HfApi.list_models(search=q, pipeline_tag="text-generation", sort="downloads", limit=50, full=False)`; extra filter toggles: instruct-only, GGUF-only, exclude gated.
- On selection, `model_info(repo, files_metadata=True)` to get: safetensors parameter count, file sizes, `gated`, `config.json` (layers, kv heads, head dim, max position embeddings, `quantization_config`), and GGUF file list.
- Gated + user hasn't accepted → stop with the licence URL **before** renting anything (check by requesting `config.json` with the token).
- Cache search results for 10 min to keep the UI snappy.

**Search coverage (2026-11-29).** The search used to send `pipeline_tag=text-generation` and drop names without "instruct/chat/-it", which hid most new chat models.

- **What was hidden:** among the top 60 results, 35 for "qwen3" (Qwen3.8 is tagged image-text-to-text), most of Gemma 4 (image-text-to-text or any-to-any), GLM-5.3-Flash, Kimi-K3, `mistralai/Mistral-7B-Instruct-v0.3` (untagged) and `DeepSeek-V3.2` (no chat word in the name).
- **Pipelines:** the search now filters client-side. It keeps text-generation, image-text-to-text, any-to-any and untagged repos, and drops embedding, reranker, ASR, TTS and OCR repos by name.
- **Base models:** likely base models are shown marked "base?" instead of hidden; `--instruct` hides them.
- **Missing weight summaries:** repos without Hugging Face's safetensors summary are shown with an unknown size, and inspecting the repo decides whether it can be served.
- **Direct entry:** typing an exact `org/repo` skips the search.

### 4.3 Sizing (`sizing.py`)

```
weights_gb   = total file size of the chosen weights (exact; better than params × bytes)
kv_per_token = 2 × layers × kv_heads × head_dim × kv_bytes (2 for fp16)
kv_gb        = kv_per_token × context_len × expected_concurrent_seqs (default 1-2 for a personal CLI)
vram_needed  = (weights_gb × 1.1 + kv_gb + 2 GB overhead) / 0.90        # engine memory fraction
disk_needed  = weights_gb × 1.2 + engine_image_gb + 10 GB
```

- Suggest the largest context ≤ model max that fits the chosen GPU; let the user override.
- If nothing single-GPU fits: suggest quantized alternatives (search `<repo> AWQ` / `GGUF`) or multi-GPU (`num_gpus` 2/4/8 with tensor parallel size = num_gpus; TP must divide attention heads).

### 4.4 GPU selection (Vast offers)

Build query from sizing:

```json
{
  "gpu_ram":      {"gte": <vram_per_gpu_mb>},
  "num_gpus":     {"eq": 1},
  "disk_space":   {"gte": <disk_gb>},
  "reliability2": {"gte": 0.98},
  "inet_down":    {"gte": 500},
  "cuda_max_good":{"gte": <engine min cuda>},
  "verified":     {"eq": true},
  "rentable":     {"eq": true},
  "type": "on-demand",
  "order": [["dph_total", "asc"]]
}
```

- Show top 20 with GPU, count, VRAM, $/hr (live), reliability, download speed, region, DLPerf.
- Toggles: interruptible (cheaper, warn), region, min reliability, multi-GPU.
- Verify field names against current Vast API docs during Phase 3; isolate them in `query.py`.

**Verified against the live API in Phase 3** (docs disagree in places; code follows the live API):

- Every path needs a trailing slash (otherwise 301 + JSON body). Listing instances is `GET /api/v1/instances/` (v0 is 410 Gone).
- Offer search `POST /api/v0/bundles/`: `gpu_name` uses spaces (`"RTX 4090"`; underscores match nothing), `gpu_ram` is MB and can sit slightly under nominal (3090 Ti = 24564), `cpu_arch: amd64` excludes ARM GB10/GB200 hosts, `allocated_storage` makes `dph_total` include disk cost.
- Create `PUT /api/v0/asks/{id}/` returns `new_contract`. With `runtype: ssh_direct` an instance has two SSH routes: direct (`public_ipaddr` + `ports["22/tcp"]`) and proxy (`ssh_host:ssh_port`, took ~30 s to accept). Prefer direct.
- Hosts can fail during startup and stay in `loading` forever while billing (seen: `docker_build() error writing dockerfile`, twice on the same machine). `wait_until` fails fast on such errors; **deploy retries must destroy the instance and exclude that `machine_id`**, not just the offer id.
- Logs: `PUT /api/v0/instances/request_logs/{id}/` returns a presigned `result_url`, fetched without the auth header after a short delay.

**Decided in Phase 4** (how deploys actually run):

- vLLM image pinned to `vllm/vllm-openai:v0.34.0` (CUDA 13.0, ~10 GB download, ~25 GB unpacked). Offers are filtered to `cuda_max_good >= 13.0` (consumer GPUs cannot use CUDA forward-compat) and `compute_cap >= 800` (Ampere+; FP4 models need 1000).
- Instances use `runtype: ssh_direct` with the engine image itself. The onstart script writes `/workspace/summon/run.sh` and starts it with `nohup`; run.sh writes `engine.log` and, when the engine exits, `exit_code`. "Engine died" is a file test, so log patterns only *explain* a failure and never trigger one on a stray warning.
- Secrets (server API key, HF token for gated models only) are exported inside run.sh (mode 700), not passed as Docker `-e` env: Vast does not reliably expose `-e` variables to onstart in SSH mode. The HF token is only sent when the model is gated.
- Each instance gets its own known_hosts file (`<data dir>/known_hosts/instance-<id>`): trust on first use, pinned for that instance; IPs/ports are reused across customers, so a shared file would raise "host key changed". The path is quoted in `-o UserKnownHostsFile=` because ssh splits that option on spaces.
- The ssh tunnel runs in its own process group, so Ctrl+C in the terminal never kills it; the app closes it.
- Retries: host-side failures (image/startup errors, SSH never answering, driver mismatch) destroy the instance and search again excluding that `machine_id`, up to 3 attempts. Model-side failures (OOM, context too long, gated, unsupported architecture) are not retried.
- Deployment API keys live in the keyring as `deployment:<name>`; `summon ls` reconciles the local DB with Vast (vanished instances marked destroyed, unknown `summon:` instances reported, never destroyed automatically).

### 4.5 Access path

Default: **SSH tunnel**. Engine binds `127.0.0.1:<port>` inside the container; CLI runs
`ssh -i <key> -p <ssh_port> -N -L <local_port>:127.0.0.1:<port> -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 root@<ssh_host>`.
Pick a free local port; restart the tunnel automatically if it dies; kill it on exit.

Optional (later): direct public port with engine `--api-key` (not allowed for Ollama).

### 4.6 Chat

- `ChatSession` keeps `messages: list[dict]`; sends full history each turn with `stream=True, stream_options={"include_usage": True}`.
- Context guard: when `prompt_tokens` approaches `max_model_len - max_tokens`, warn and offer `/compact` (drop oldest turns, keep system prompt) — summarization can come later.
- Persist every message to SQLite immediately (crash-safe).
- Metrics: TTFT, tokens/sec, tokens per turn; shown in toolbar.
- Update `last_activity_at` on each turn (feeds idle auto-destroy).

**Decided in Phase 5:**

- Streaming renders block by block: a reply is split at blank lines outside code fences and `$$…$$`; finished blocks are printed for good (math converted then, since a finished block holds complete LaTeX) and only the unfinished block lives in a small `rich.live` region. Long replies scroll normally instead of fighting the terminal height. This replaces "convert on completion" from 4.9.
- Math conversion: flatlatex with `allow_zw=False` (keeps `(n(n+1))/2` readable instead of tiny glyphs) and `keep_spaces=True`, plus ~60 aliases models commonly use (`\le`, `\dfrac`, `	ext{}`, `\left/
ight`, `\implies`, function names...). Any command left unconverted means the segment is shown as raw LaTeX; pylatexenc is only a fallback for flatlatex crashes, because it silently drops unknown commands.
- Thinking models: a leading `<think>…</think>` block or a `reasoning_content` delta is shown as "Thinking… (N tokens)" then "(thought for N s)", and not sent back in later turns.
- Context: `max_tokens` per request shrinks to the room left; a message that cannot fit is refused before sending (`/compact` or `/new`); a warning appears when the next reply might not fit.
- Ctrl+C during a reply closes the stream and keeps the partial reply. A lost connection reopens the tunnel and retries once.
- REPL commands as in 1.3, plus `/retry`, `/compact`, `/title` (`/save` alias; saving is automatic), `/clear`; `//text` sends a message starting with `/`. `summon history list|show|export|delete` works offline.
- After `summon deploy` reaches READY it drops straight into the chat; `--yes` keeps the non-interactive test-message path.

### 4.7 Credits & cost

- Balance: `GET /users/current/` (credit field) — refresh every 60 s in REPL toolbar, and on `credits`.
- Session cost (estimate): `dph_total × hours since instance start`, per deployment; summed in `summon ls`.
- Burn rate: sum of `dph` of all running summon instances → "≈ N hours of credit left".
- Guards: confirm screen shows cost; configurable `budget.max_dph` and `budget.min_balance` (refuse/warn); warn at balance < $X.
- Idle auto-destroy: while the CLI is running, a background task destroys after `idle_timeout` (default 30 min). Also set an on-instance watchdog in the onstart script (self-shutdown via Vast API after N hours) as a safety net if the laptop disconnects — optional, Phase 6.

**Decided in Phase 6:**

- `summon credits`: balance, burn rate of *every* instance on the account (instances summon did not create drain the same balance, so they count, but are labelled and never touched), hours left, and the recorded spend of finished deployments.
- Budget guards: offers above `budget.max_dph` are refused; a deploy is refused when the balance would last less than `budget.min_hours` (default 15 min) at the offer's price; a warning below `budget.min_balance`.
- Final cost: `destroy_deployment` reads the instance's uptime × $/hr just before destroying and stores `cost_usd` (retries on one deployment add up). `summon ls --all` shows it.
- Idle auto-destroy (local): the chat tracks the last input; inside the last 2 minutes the status bar shows a countdown, then the prompt is closed from the background thread (`app.exit` via `call_soon_threadsafe`) and the instance is destroyed without asking. Paused while a reply is generating; `deploy.idle_timeout_minutes = 0` disables it. No background prints, so the prompt never gets garbled.
- Safety net (on the instance): the onstart script starts `watchdog.sh`, which destroys the instance after `deploy.orphan_timeout_minutes` (default 120) without a heartbeat. summon touches `/workspace/summon/heartbeat` over SSH while deploying, every 5 minutes during chat and `summon tunnel`, and after each reply. The watchdog uses Vast's per-instance `CONTAINER_API_KEY`/`CONTAINER_ID` (read from `/proc/1/environ` if onstart lacks them), never the user's account key. It writes `armed N` or `no-key` to `watchdog.status`; the CLI warns after deploy if it is not armed.
- Ctrl+C while Vast is still creating the instance: the instance is found by its unique label and destroyed. Any crash during chat prints a "still running and billing" reminder. `summon deploy` starts with a banner if summon instances are already billing.

### 4.8 Reconcile & safety

- On every start: list Vast instances with label prefix `summon:`; mark DB entries destroyed if gone; adopt unknown labelled instances; print a banner if anything is running and billing.
- Records with no instance: re-attach a live instance carrying their label, else mark them failed after an hour (a deploy that died between attempts).
- On exit with running instances: reminder with cost/hour.
- Never print secrets; redact tokens from logs and error messages.

### 4.9 Math rendering (`chat/render.py`)

Models reply in Markdown with math written as LaTeX. Rich renders the Markdown; math is converted separately.

| Mode | Output | Status |
| --- | --- | --- |
| `unicode` (**default**) | `\frac{a}{b} + \alpha^2 \le \sum_{i=1}^n x_i` → `a/b + α² ≤ ∑ᵢ₌₁ⁿ xᵢ` | v1 |
| `raw` | LaTeX source, syntax-highlighted as inline code / code block | v1 (fallback + user choice) |
| `image`, `browser` | Typeset PNG inline (Sixel/Kitty/iTerm) or KaTeX HTML page | Later idea (section 9) |

Pipeline per assistant message:

1. **While streaming**: render plain Markdown only; partial LaTeX (`$\frac{a}{`) cannot be converted.
2. **On completion**: split text into Markdown and math segments by delimiters `$$…$$`, `\[…\]` (display) and `$…$`, `\(…\)` (inline).
   Skip anything inside code spans / fenced code blocks; treat `$` followed by a digit and a space (e.g. `$5 and $10`) as currency, not math.
3. Convert each math segment with `flatlatex`; if it raises or leaves unsupported commands, try `pylatexenc`; if that fails, show the segment in `raw` mode.
4. Display math → its own centered line; inline math → substituted in place. Re-render the message in the same `Live` region.
5. History stores the **original** text, so `/export` and `/math raw` always have the exact LaTeX.

Configuration: `chat.math = "unicode"` in `config.toml`, `--math unicode|raw` flag on `summon chat`, `/math` to switch mid-session (re-renders the last reply).
System prompt suffix: “Write math in LaTeX using `$…$` for inline and `$$…$$` for display.” (keeps delimiter detection reliable).

Known limits of `unicode`: fractions become `a/b`, matrices and multi-line alignments stay hard to read, and only some letters have Unicode sub/superscripts (falls back to `_(…)` / `^(…)`).

---

## 5. Build phases

Each phase ends with something you can run.

| Phase | Deliverable | Done when |
| --- | --- | --- |
| **0. Scaffold** | `uv init --package summon`, deps, Typer app, `summon --version`, ruff/pytest config | `uv run summon --help` works |
| **1. Config & secrets** | `paths`, `config`, `secrets`, `init` wizard with live validation | `summon init` stores + validates all three credentials |
| **2. Hugging Face** | search, inspect, GGUF file picker, gated check, `sizing.py` with tests | `summon models search qwen` shows table with VRAM estimate |
| **3. Vast client** | offers search, create, show, destroy, logs, user, ssh keys; `gpus search` | Manually rent + destroy a cheap instance from the CLI |
| **4. First deploy (vLLM only)** | engine abstraction, vLLM adapter, orchestrator, tunnel, health, progress UI | `summon deploy` gets Qwen2.5-0.5B-Instruct to READY and `curl` works through tunnel |
| **5. Chat REPL** | session, streaming, slash commands, SQLite history, toolbar, Unicode math rendering | Multi-turn chat with saved history, reload with `/load`; math replies render as Unicode, `/math raw` shows source |
| **6. Cost & safety** | balance, burn rate, budget guards, idle auto-destroy, reconcile, Ctrl+C handling | No path leaves an instance running without the user being told |
| **7. More engines** | SGLang, Ollama, llama.cpp adapters + auto-recommendation | Same model deploys on each compatible engine |
| **8. Polish** | main menu, `status`, `logs -f`, multi-GPU / TP, interruptible offers, `--json` output, README, `uv tool install`, download progress + stall detection (below) | A new user installs and chats in < 15 min of their time; a slow or stuck weight download is visible and never bills silently |

**Phase 8 additions: weight download visibility.**

The engines log nothing while they download weights. On a live deploy (DeepSeek-R1-Distill-Qwen-32B, about 65 GB), "Download the weights" ran for over 30 minutes. It averaged about 20 MB/s on a host that advertised at least 300 Mbps, with stretches at 0 MB/s and several partial files frozen for 20 minutes or more. Nothing in the UI showed whether it was slow or stuck.

1. **Download progress.**
   - **Where the numbers come from:** the status command (`status_command(engine.download_dir)`) also prints the bytes on disk in the engine's download folder: `du -s -B1`, block usage rather than apparent size, because Ollama preallocates its partial files.
     - vLLM and SGLang: `/workspace/huggingface`. `HF_HOME` is now set explicitly, so the path is known.
     - llama.cpp: `/workspace/models` (`LLAMA_CACHE`).
     - Ollama: `/workspace/ollama`.
   - **How it is shown:** `deploy/download.py` (`DownloadTracker`) compares the bytes with `DeploySpec.download_bytes`, the weight bytes `hub.inspect` knows for the chosen files or variant. The Download step reads, for example, `38.0 / 65.0 GB · 21 MB/s · ~20 min left`, using decimal GB like Hugging Face.
   - **Speed:** averaged over the last 60 seconds, so short bursts and pauses don't make the estimate jump.
   - **Engine timeout:** `Timeouts.engine_s` now counts from the last download progress. A slow but steady 65 GB download no longer fails at a fixed 45 minutes.
2. **Stall detection.**
   - **Trigger:** the bytes grow by less than 1 MB for `deploy.download_stall_minutes` (default 10; 0 turns it off).
   - **Only when it can be judged:** stalls are only declared when the expected total is known and not yet reached (98% counts as reached). A finished download whose engine is busy loading is never called stalled.
   - **What happens:** a `DeployError` with `host_problem=True` and `resumable=True`. Attended deploys choose between "Destroy it and try another machine" (excluding this machine_id), "Keep waiting on this machine" (`Orchestrator.resume`, same instance, the stall clock restarts), "Destroy and stop" and "Keep it running".
   - **`--yes`:** summon retries on another machine, up to the existing retry limit.
   - **Slow, not stalled:** when the time left exceeds `deploy.max_download_minutes` (default 45), summon warns once with the estimated cost of waiting. This needs at least 60 seconds of measurements.
   - **Tests:** `tests/test_download.py` covers growing, flat, tiny-growth and slow byte counts, resume, and the wizard paths.
3. **Stale records.** A deploy that ended with no instance stayed "creating" forever. That happens with a failed attempt, then the reset for a retry, then Ctrl+C or a closed terminal at the GPU picker. Two fixes:
   - **When a deploy ends:** `deploy()` now marks the record failed if it has no instance.
   - **Records left over from before:** `reconcile` (every `ls`) re-attaches an instance that matches the record's label. Otherwise, after an hour, it marks the record failed.

**Phase 8 decisions (the rest).**

- **Main menu:** plain `summon` opens `ui/menu.py`. The items depend on state: "Set up credentials" when there is no Vast key, and "Chat"/"Manage deployments" only when something is running. Every item calls the same function as its subcommand, and errors return to the menu. Without a terminal (pipes, CI), plain `summon` prints the version and points to `--help` instead.
- **New commands:** `summon status NAME` (record, Vast state, bytes downloaded, last log lines) and `summon logs -f` (`tail -F` over SSH, with a heartbeat so the watchdog stays quiet).
- **Multi-GPU:** vLLM and SGLang use tensor parallelism, which divides each layer's attention heads, so `num_attention_heads % N == 0`. The KV heads must divide too, unless there are fewer than N, in which case N must be a multiple of them. `ArchConfig.num_heads` now records the attention heads. llama.cpp and Ollama split by layer and accept any count. When no single GPU fits, the wizard offers only the counts that work (2/4/8). With `--yes` it refuses and suggests `--gpus N`: renting several GPUs is the user's decision. `--gpus` with a count that doesn't divide is refused before any search.
- **Interruptible (`--interruptible`):** a `type=bid` search returns `dph_total` as the minimum bid plus storage (checked live: $0.0617 against $0.075 on demand for the same GTX 1080 Ti). summon bids `min_bid × 1.1` (`Offer.bid_price`) and records $/hr with that margin. Deployments store `interruptible` (DB migration 4). `ls` and `status` flag a stopped bid instance as probably outbid. The confirm step warns that the disk keeps billing while it is stopped.
- **`--json`:** on `ls`, `status`, `credits`, `gpus search`, `models search` and `history list`. It prints plain JSON on stdout (`ui.cli_support.emit_json`) and never includes API keys.
- **Install:** `uv tool install git+file:///…` was checked in throwaway `UV_TOOL_DIR` and `UV_TOOL_BIN_DIR` folders. It installs in about 10 seconds, and `summon --version` and `--help` work from the installed copy.
- **Conversation export** already existed (`history export`, `/export`). Phase 8 adds nothing there.

**Phase 8 live test (2026-11-28): what real machines changed.** Three deploys with `--yes` all reached a model reply. Total cost about $0.08.

| Deploy | Result |
| --- | --- |
| vLLM, interruptible, Qwen2.5-1.5B | Ready on the 3rd machine. One offer was taken before renting; one instance was outbid and detected. The new `/workspace/huggingface` path works. |
| Ollama, Qwen2.5-0.5B GGUF Q4_K_M | 491 MB measured, matching the file. Counting blocks on disk handles Ollama's preallocated files. |
| vLLM on 2× RTX 3060 Ti, Qwen2.5-0.5B | Tensor parallelism works (36 tok/s). That host took 19 minutes to start the image. |

Fixes from the run:

- **Outbid instances look like nothing at all.** Vast shows `is_bid` with `cur_state`/`intended_status` "stopped", an empty `actual_status` and no message; the dashboard says "outbid". summon waited for the 25-minute image timeout. Now `Instance.outbid` drives `Instance.failure`, so the deploy fails over at once (seen live: "Instance 63012446 failed on the host: outbid"). `ls` and `vast instances` show "outbid".
- **Silent hosts:** a machine with no container status and no message for 10 minutes (`Timeouts.no_start_s`) is dropped as a host problem. A host that is still pulling the image reports messages and keeps the full 25 minutes.
- **Transient API errors:** a 429 or network error while polling an instance no longer fails the deploy. `wait_until` skips the poll, and gives up after 6 errors in a row.
- **Hugging Face cache layout and double counting:** huggingface_hub 2.x downloads to `hub/models--…/blobs/<sha>.incomplete`, then moves the finished file into a shared `hub/blobs/<xx>/<sha>`. For a moment the file is on disk twice: 4.3 GB measured for a 3.1 GB model. `DownloadTracker` therefore judges growth between consecutive measurements and bases "done", the ETA and the display on the current count, not the peak. A dip after the double count no longer hides the next file's progress or causes a false stall.
- **Bids at the minimum plus 10% were outbid twice within minutes.** The margin stays at 10% for now, but interruptible rentals are clearly best effort. `--yes` retries up to 3 machines.

**Faster restarts and downloads (after Phase 8, user request: setup and downloads too slow).**

Measured: the engine image start was 21 s on a host that had the image cached and 10–19 min elsewhere (vLLM, 10 GB). Weight downloads ran at 17–25 MB/s on deploy hosts, against 250–350 MB/s on a good host.

- **Pause/resume** (`ui/pause.py`; `summon pause|resume`; a "Pause it" choice when chat ends; `deploy.idle_action = pause`):
  - **Pause:** `PUT state=stopped` keeps the instance's disk, so the image and the weights stay. Status becomes `paused` (still active: it bills disk), with `storage_dph = offer.storage_cost × disk / 730` (DB migration 5).
  - **Costs:** they add up across stretches. `cost_usd` holds the finished stretches; the current one runs from `running_since` (after a resume) or `paused_at`. See `billing.cost_so_far`.
  - **Resume:** `state=running`, wait for the instance to leave "exited", `wait_instance`, `connect`, `ENGINE_RESTART_COMMAND`, then `wait_engine`.
  - **Engine restart:** it starts run.sh and the watchdog over SSH unless they already run, whether or not Vast re-ran onstart. Processes are found through `/proc`, because minimal images lack pgrep. The patterns are written so they can't match the command's own text.
  - **GPU taken while paused:** the instance doesn't start within 5 minutes. summon stops it again so it can't start billing unattended, then offers a fresh deploy of the same model or keeping it paused.
  - **Interruptible instances can't be paused.**
  - **Live (llama.cpp, GTX 1070):** pause took 32 s. Resume took 54 s to a reply: image 28 s, weights 3 s from disk (no download), watchdog back. The fresh deploy took about 3 min on the same host. Disk while paused: $0.005/hr.
  - **Live bug, fixed:** right after the start request Vast still reports `actual_status="exited"` with `intended_status="running"` ("success, running …"). The startup failure check read that as a dead host.
- **Faster Hugging Face downloads:** live A/B on one 4.85 Gbps host, a 3.1 GB file, alternating runs.

  | Setting | Speed | Peak RAM |
  | --- | --- | --- |
  | default | 249 / 283 MB/s | 1.1–1.8 GB |
  | `HF_XET_HIGH_PERFORMANCE=1` | 329 / 351 MB/s (+25%) | 2.2 GB |

  It is now on for vLLM and SGLang (`HF_ENV`). The bigger factor is the host's real network: the same downloader got 10× less on the slow deploy hosts.
- **Download fees:** Vast hosts charge per GB downloaded (`inet_down_cost`: median $0.005/GB, up to $0.04/GB across 40 offers). summon's cost estimates did not include this. The GPU list now has a "Weights DL" column with the fee for this model on each host, and the confirm step shows it when it is $0.01 or more.
  - **Unexplained gap:** the account balance fell about $0.85 more than summon's recorded costs on 2026-11-28. Download fees and time before the container starts (not counted in Vast's uptime-based estimate) are the likely causes. Vast's v1 invoices endpoint rejected every date format tried, so this is not confirmed.

**Time to ready (2026-11-29, user request: what else can we do about download speed and commissioning).** Neither can be fixed on our side: both are the host's network and Docker. What summon controls is which hosts it picks, how much it downloads, and how long it waits on a bad host.

- **Offers ranked by time to ready** (`deploy/readiness.py`):
  - **Estimate:** setup ≈ 60 s boot + (compressed image + weights) ÷ (advertised `inet_down` × 0.5, capped at 400 MB/s) + weights ÷ 1.5 GB/s load + 45 s warm-up. The 0.5 factor comes from the live measurements above. The UI shows the figure with a "~".
  - **Ranking:** the wizard fetches 40 offers by price and sorts them by first-hour cost = $/hr × (setup + 1 h) + download fees (image + weights), then shows the top 10. Hosts whose weight download alone would exceed `deploy.max_download_minutes` are hidden, unless that would hide them all.
  - **Effect on small models:** setup barely differs between hosts, so the order stays close to price.
  - **Live check (DeepSeek-R1-Distill-Qwen-32B, 65 GB, search only):** the cheapest host ($1.28/hr, 641 Mbps, about 34 min to ready) moved to #10. First is a 4985 Mbps host at $1.51/hr, about 7 min to ready.
  - **UI:** the GPU table gains "Ready" and "1st hour" columns. The pick list and the confirm panel show the estimated time to ready.
- **Duplicate weights:**
  - **vLLM** (checked in its source): when the repo has a shard index it reads it first and downloads only the shards it lists. Repos with `consolidated*.safetensors` switch it to Mistral format, which downloads only the consolidated file. Either way it fetches one copy.
  - **SGLang** downloads every root-level `*.safetensors` match (huggingface_hub's fnmatch also matches subfolders) and drops the duplicates only after downloading. That is twice the download for Mistral repos: 29 instead of 14.5 GB for Mistral-7B-Instruct-v0.3, and 96 instead of 48 GB for Mistral-Small-3.2-24B.
  - **Fix:** `inspect.duplicate_weights()` finds the duplicate copies (consolidated files next to the shards, and safetensors in subfolders). When there are any, SGLang's run.sh first runs `snapshot_download(local_dir=$HF_HOME/local/<repo>, ignore_patterns=duplicates + other weight formats)` and serves that folder. Repos without duplicates are unchanged.
  - **Live (Mistral-7B-Instruct-v0.3, SGLang, RTX A5000 US):** 14 files fetched; on disk only the three shards (14.5 GB), no `consolidated.safetensors`, HF_HOME 14 GB in total. Image 6m29s, weights 2m36s, load 56s, replied at 13 tok/s.
- **Hosts in China are excluded by default** (`deploy.exclude_countries = ["CN"]`, user decision 2026-11-29):
  - **Why:** huggingface.co is often unreachable from China, and the ranking had put a Chinese host first for Mistral-7B.
  - **How:** the search sends `geolocation: {notin: [...]}`, which Vast honours (checked live: 16 of 200 offers were CN before, 0 after). It applies to the wizard and to `gpus search`.
  - **Overrides:** an explicit `--country` replaces the exclusion. `summon config set deploy.exclude_countries off` turns it off, and a comma-separated value sets the list.
- **Base models (2026-11-29, user request: make them useful through summon).**
  - **Problem:** base models are trained to continue text. Most have no chat template, so vLLM's chat API returns 400 ("default chat template is no longer allowed"), while llama.cpp and Ollama improvise a format the model never learned. Even with a template (Qwen2.5 and Llama-3 base ship one), replies tend to run on.
  - **Pre-rent check:** `inspect` sets `chat_template` from `chat_template.jinja`/`.json`, the `chat_template` key in `tokenizer_config.json` (safetensors), or the HF API's GGUF metadata. It is None when unreadable (gated without access). `looks_base` reuses the instruct-name/`conversational`-tag check.
  - **Live checks:**
    - No template: Mistral-7B-v0.1 and Pythia-1b (safetensors), TheBloke/Mistral-7B-v0.1-GGUF.
    - Template present: Qwen2.5-0.5B (base), Llama-3-8B base GGUF.
  - **Wizard:** when there is no template, or it looks like a base model, it says so and looks for the instruct sibling with `instruct_candidates()`. It offers the sibling as the recommended choice; with `--yes` it only prints it. GGUF switches keep the same quantization. `models info` gains a "Chat" row.
  - **Instruct name rules:** `-pt` → `-it`, `-Base` → stripped or `-Instruct`, `-vX` → `-Instruct-vX`, otherwise `-Instruct`/`-it`/`-Chat`. A `-GGUF` suffix is kept.
  - **Instruct lookup, live:** Mistral-7B-v0.1 → Mistral-7B-Instruct-v0.1, gemma-3-1b-pt → gemma-3-1b-it, Qwen3-8B-Base → Qwen3-8B, Qwen2.5-7B → Qwen2.5-7B-Instruct. Pythia has none.
  - **Chat modes** (`chat/session.py`):
    - **chat:** the server's chat API, as before.
    - **transcript:** the plain completion API with a script: preamble (or the `/system` prompt), two example exchanges, then `User:`/`Assistant:` turns ending in `Assistant:`. It stops at `\nUser:`/`\nAssistant:`.
    - **complete:** raw text continuation. `/more` continues the last reply in transcript and complete modes, and `/stop` adds stop sequences (OpenAI's limit is 4).
    - **Base-model defaults:** leaving chat mode sets temperature to at most 0.6 and `frequency_penalty` to 0.3 (standard OpenAI field, accepted by all four engines). Returning to chat mode resets the penalty.
  - **Recording the mode:** the deployment stores `chat_mode` (DB migration 6). It is "transcript" only when the check found no template. The chat starts in that mode with an explanation, and the `--yes` smoke test uses the completion API too.
  - **Runtime fallback:** a 400 on the chat API that mentions a chat template switches the session to transcript mode, prints a note and retries the turn. This covers unknown (gated) templates and older deployments.
  - **Live (EleutherAI/pythia-1b, no chat template, vLLM, RTX 3060, about $0.02):**
    - **Smoke test:** the transcript test message replied and stopped at the next turn.
    - **Transcript:** "Paris", then "Berlin" (from context), at temperature 0.6 with penalty 0.3.
    - **Fallback:** a chat-mode session got vLLM's 400, switched to transcript mode, printed the note and answered.
    - **Complete:** it continued the text, and `/more` kept going.
  - **Fixes from this run:**
    - Transcript replies are trimmed of the newline the stop sequence leaves.
    - The slow-download warning waits until 200 MB or 5% of the weights have arrived. It had fired at the start, "0.0 / 2.1 GB · ~17.2 h left", while the downloader fetched small files.
- **Racing hosts** (`--race N`, `deploy.race_hosts`, default 1, at most 3):
  - **Setup:** `Orchestrator.race` rents the next-best offers on other machines alongside the chosen one, with the same label and onstart.
  - **Winner:** the first instance that is running with SSH. The others are destroyed straight away, and in a `finally`, so this also covers errors and Ctrl+C.
  - **If a spare wins,** the deployment switches to it (instance, offer, machine, $/hr) and the original instance is destroyed.
  - **Cost:** each loser's minutes are added to `cost_usd`.
  - **Failures:** a host that fails, or reports nothing for `no_start_s`, drops out. If all drop out, the error is a host problem. The chosen instance is left for the wizard to clean up as before.
  - **Off for `--offer`,** where the user picked one specific machine.
  - **Price:** the confirm step shows the estimated cost of each extra host: $/hr × time until the image is running + the image download fee.
  - **Live (Qwen2.5-0.5B, vLLM, `--race 2 --yes`, about $0.065 in total):**
    - **Race 1:** the spare dropped out silently. The primary (RTX 3060 Ti) started after 20 min and then refused SSH ("Permission denied (publickey)" via the proxy: a host problem). It was destroyed and the deploy retried.
    - **Race 2:** the primary (RTX 3060) started first, after 11 min. The spare (RTX 4060) was destroyed, the deploy reached ready, and no instances were left.
    - **Fixes from this run:**
      - A spare dropping out is now printed with its reason.
      - Image pulls are now estimated at no more than 20 MB/s (`IMAGE_RATE`). The network-only estimate said "~5 min" for pulls that took 11 and 20 min. The 10 GB vLLM image now estimates about 9 min, which errs high on good hosts (the SGLang run above pulled 14.5 GB in 6.5 min).

**Full-screen app (2026-11-30, user request: `summon` opens its own UI, like neovim).** The user chose a full-screen app over an interactive shell.

- **Entry points:** plain `summon` on a TTY opens `summon.tui.app.SummonApp`, built with Textual 8. The questionary menu stays available as `summon menu`, and pipes and CI still get the version line.
- **Layout:**
  - Title bar: version, balance, ready count and the running task.
  - Left: the deployments table (`j`/`k`) and an account panel with balance, burn rate, hours left and summon's spend.
  - Right: tabs for Overview (`tables.deployment_view`), Chat, Logs (`tail -n 300` over SSH every 4 s while the tab is visible) and Output.
  - A `:` command line (`tui/commands.py`, argparse) and a footer of key bindings.
- **No duplicated logic:** the wizards run unchanged in worker threads, through `tui/bridge.py`.
  - **`TuiPrompter`:** the `Prompter` protocol as modal dialogs (select, confirm, text and secret). The worker blocks until the user answers, and Esc raises `Aborted`.
  - **`pane_console`:** a rich Console with `force_terminal=True` (colours) and `force_interactive=False` (no spinners or live redraws). Each line goes to the Output pane via `call_from_thread`.
  - **`summon.ui.live`:** the deploy and resume progress views go through a swappable factory instead of `rich.Live`. The app draws them in the Output pane and refreshes them 4×/s.
  - **`run_deploy(on_ready=...)`:** replaces the terminal ending (REPL, then the destroy question). The app closes the wizard's tunnel and opens the chat pane.
- **Chat pane:**
  - `chat/launch.py` was split into `connect()` (reach, tunnel, wait until ready) and `build_chat()` (session plus `ChatApp`, no REPL). `summon chat` uses the same two pieces.
  - The pane streams `ChatSession` replies itself (throttled to 20 updates/s) and shows the rendered Markdown and math when a reply ends.
  - Slash commands go through `ChatApp.handle`, with its console writing into the pane. `/retry` and `/more` use the streaming path, and Ctrl+X stops a reply by raising `KeyboardInterrupt` from the event callback, which the session already handles.
  - `ChatApp.tick` keeps the idle timer, balance and watchdog heartbeat. Idle → `end_of_session(reason="idle")`, which destroys or pauses as configured.
- **Safety:**
  - One task at a time: deploy, pause, resume, destroy and init.
  - Destroy asks first, defaults to No and checks the `summon:` label.
  - Quitting with deployments that still have an instance (paused ones included) offers keep / destroy all / cancel. Quitting during a task asks first, since anything already rented keeps billing.
  - Errors in tasks are printed in the Output pane, and the app never crashes from them.
  - Background refresh: DB every 2 s, Vast reconcile and account every 30 s.
- **First run:** with no Vast key, the app starts the init wizard in dialogs.
- **Bug caught by mypy:** `self.task` would have shadowed Textual's internal `MessagePump._task` attribute (renamed to `busy_task`).
- **Tests:** `tests/test_tui.py` drives the app with Textual's pilot. It covers the sidebar, j/k, the command line, help, `:set`, wizard dialogs (select, confirm, cancel), one task at a time, destroy confirmation, the quit flows, and chat streaming with commands and `/exit`.
- **Live check:** a headless run against the real account loaded the balance and spend through the background refresh.
- **Not yet done by hand:**
  - A full deploy → chat → destroy cycle in a real terminal.
  - Windows Terminal rendering of every pane.

**Files in and out of a chat (2026-11-30, user request: upload documents, download files the model generates, e.g. "create a LaTeX file for this response").** See `chat/files.py`.

- **In: `/attach`** reads the document locally and wraps it as `<document name="...">…</document>` ahead of the user's text in the next message.
  - **Formats:** text and code (utf-8, then utf-16, then cp1252, CRLF normalized), PDF via `pypdf` (new dependency, text with `[page N]` markers; scanned PDFs get an OCR hint) and `.docx` (XML read from the zip, no Word library).
  - **Refused:** images (no vision support yet), binaries, and files over 20 MB.
  - **Context:** it warns when attachments plus history exceed 80% of the context.
  - **Paths:** one existing path is taken whole, spaces and all. Otherwise `shlex(posix=False)` splits the words and keeps Windows backslashes.
  - **Saved messages** show `[attached: name]` instead of the full text (REPL replay, `history show`, the app's history view).
  - **In the app,** `/attach` with no path opens a `FilePicker` (DirectoryTree plus a path input, so drag-and-drop works).
- **Out: models write files as fenced blocks.** `code_blocks()` finds each block and the name the model gave it:
  - after the language (```` ```latex answer.tex ````, `latex:answer.tex`, `title="answer.tex"`);
  - or ending the line before the block (`**plot.py**`, ``File: `src/main.rs` ``). The extension must start with a letter, so "version 1.0." is not taken as a file.
  - **Prompting for names:** the chat system prompt now asks for names that way (`FILE_HINT`, next to the math hint).
  - **After each reply,** the chat lists the files it found ("Files in this reply: answer.tex (/save)").
  - **`/save`:**
    - Saves the file, or lists them when there are several. `/save N [name]` saves one, `/save all` saves every one, and `/save reply [name]` saves the whole reply as Markdown.
    - Unnamed blocks get `summon-<conversation>-<n>.<ext>` from the language.
    - Files go to `chat.files_dir` (default Downloads/summon). Existing files are never overwritten (answer-2.tex), and directory parts are dropped so a name can't escape the folder.
  - **Removed alias:** `/save` was an old alias for `/title`. It now saves files; `/title` still renames the conversation.
- **Bugs caught by the tests:**
  - CRLF line endings leaked into attachments.
  - An unquoted path with a space attached a different file that happened to exist (`C:\Users\<first word>`).
  - Quitting the app while a chat was open crashed in `on_unmount` (it printed into a pane that was already removed).
- **Not yet tried with a live model.**

Suggested first test model: `Qwen/Qwen2.5-0.5B-Instruct` (≈1 GB, ungated, runs on any GPU) — fast cycles, cents per test.

---

## 6. Testing strategy

- **Unit (offline)**: sizing math against hand-computed examples; engine command/env generation (snapshot tests); Vast query builder; log-line → phase mapping; slash-command parsing; math rendering (delimiter splitting, currency `$` not treated as math, code blocks untouched, fallback chain unicode → raw) with golden-output tests.
- **HTTP mocks**: `respx` fixtures for Vast and engine endpoints (create → booting → running; OOM failure; 401 gated failure).
- **Fake engine**: tiny local FastAPI server that imitates `/v1/chat/completions` streaming, so the REPL is testable without a GPU.
- **E2E (manual, costs money)**: `scripts/smoke.py` deploys 0.5B model on cheapest offer per engine, sends one message, destroys. Run before releases.

---

## 7. Risks & mitigations

| Risk | Mitigation |
| --- | --- |
| Orphaned instances burning credit | Labels + reconcile on start, idle auto-destroy, exit prompts, optional on-instance watchdog |
| Slow cold starts (large images, slow hosts) | Filter by `inet_down`; show phase progress + ETA; consider Vast templates with cached images later |
| Model doesn't fit / OOM at load | Conservative sizing, detect `out of memory` in logs, suggest smaller context or bigger GPU |
| Engine doesn't support architecture | Warn from `config.json` `architectures`; detect "not supported" in logs; fall back to other engine |
| Gated model 401 after renting | Pre-check access with token before renting |
| Vast API changes | All endpoints/fields in `providers/vast/`; contract tests against recorded responses |
| Windows quirks (ssh, colors, keyring) | Use system OpenSSH, Rich handles colors, test on Windows early (your dev machine is Windows) |
| Exposed endpoints | Bind engine to 127.0.0.1, SSH tunnel only by default |

---

## 8. Getting started (Phase 0 commands)

```bash
cd cloud-llm-tool
uv init --package --name summon .
uv add typer rich questionary prompt_toolkit httpx openai huggingface_hub keyring \
       pydantic pydantic-settings platformdirs flatlatex pylatexenc
uv add --dev pytest pytest-asyncio respx ruff mypy
uv run summon --help
```

`pyproject.toml` entry point:

```toml
[project.scripts]
summon = "summon.cli:app"
```

## 9. Later ideas

- `/edit`, next steps: documents too long for the context (send only the sections a
  request is about); tracked changes in Word output, so edits can be reviewed in Word;
  `.pptx` and `.xlsx`.

- Research, next steps (after `/research` with arXiv and Semantic Scholar):
  - General web search for non-paper questions: a search API (Brave, Tavily, Exa) or a
    self-hosted SearXNG, fetching the top pages in parallel and extracting their text.
  - `/research --full`: fetch the PDFs of the top few papers (arXiv) and send their text,
    not only abstracts.
  - Automatic tool calling: the model decides when to search (vLLM tool-call parsers for
    Qwen and others), instead of the user typing `/research`.
  - OpenAlex as a keyless source of citation counts when Semantic Scholar has no key.

- Multiple simultaneous deployments, switch with `/model`.
- Extra math modes: `image` (matplotlib mathtext → PNG shown inline via Sixel/Kitty/iTerm, auto-detected; Windows Terminal 1.22+ and VS Code terminal support it) and `browser` (`/render` opens the reply as a KaTeX HTML page).
- Expose the tunnelled endpoint for other local tools (`summon serve-local` → print `OPENAI_BASE_URL`).
- Other providers (RunPod, Lambda) behind the same `providers/` interface.
- Persistent volume to cache weights between deployments.
- **Serve your own fine-tunes as LoRA adapters** (the main reason to pick a base model):
  - Deploy a base model with one or more adapters (Hugging Face repos or local folders uploaded over SSH). vLLM supports this with `--enable-lora --lora-modules name=path`, and SGLang with `--lora-paths`.
  - Each adapter appears as its own model name on the API.
  - In chat, `/adapter <name>` switches between them, with no restart.
  - Sizing has to add adapter memory and `--max-lora-rank`.
  - Deploying a fully merged fine-tune already works today, like any other repo.
- Embeddings models, vision models.
