# summon

Run open LLMs from Hugging Face on a rented Vast.ai GPU and chat with them in your terminal.

You pick a model, summon picks an engine (vLLM, SGLang, llama.cpp or Ollama) and finds a GPU
that fits it. You confirm the price, and a few minutes later you are chatting. When you are
done, summon destroys the GPU so billing stops.

```
$ summon deploy -m Qwen/Qwen2.5-7B-Instruct
Engine: vLLM (vllm/vllm-openai:v0.34.0)
Needs >= 21.4 GB VRAM per GPU and 55 GB disk at 32,768 tokens of context.
...
✓ Rent the GPU                 0s
✓ Start the engine image    4m17s
✓ Connect over SSH             3s
✓ Download the weights        58s
✓ Load into GPU memory        41s
✓ Ready
> what is the integral of x² from 0 to 3?
```

## What you need

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which installs summon and
  its Python.
- **A Vast.ai account with credit.** A few dollars goes a long way: small models run on
  $0.05–0.20/hr GPUs.
- **An OpenSSH client**, which summon uses to reach the GPU. macOS and Linux have one. On
  Windows: Settings > Apps > Optional features > OpenSSH Client.
- **A Hugging Face account (optional).** You only need a token for gated models such as Llama
  and Gemma.

## Install

summon is installed from this git repository. It is not on PyPI.

```bash
uv tool install git+<repo-url>    # installs the `summon` command
summon init                       # Vast.ai key, SSH key, optional Hugging Face token

uv tool upgrade summon            # update to the latest commit
uv tool uninstall summon          # remove
```

To install a branch or tag, add it to the URL: `git+<repo-url>@v0.1.0`.

`summon init` checks each credential as you enter it. It creates an SSH key for summon and
registers it with Vast.ai. It stores the secrets in your system keyring.

## Quick start

Run `summon` with no arguments to open the full-screen app. It works like neovim: it takes
over the terminal until you quit.

```
 summon 0.1.0 · balance $10.84 · 1 ready
┌ Deployments ─────────────────┬ Overview  Chat  Logs  Output ─────────────────┐
│ qwen2.5-7b-a1f3  ready  0.32 │ > what is the integral of x² from 0 to 3?     │
│ mistral-7b-c2d4  paused 0.24 │ ∫₀³ x² dx = [x³/3]₀³ = 9                      │
│                              │ 41 tok/s · 38 tokens                          │
│ Balance  $10.84              │                                               │
│ Burn     $0.320/hr           │ Message Qwen/Qwen2.5-7B-Instruct...           │
└──────────────────────────────┴───────────────────────────────────────────────┘
 q Quit  d Deploy  c Chat  l Logs  p Pause  r Resume  x Destroy  h History  : cmd
```

- **Left:** your deployments, with their status and $/hr. **j** and **k** (or the arrow keys)
  move between them. Below them: your balance and how fast you are spending it.
- **Right:** tabs for the selected deployment:
  - **Overview:** details and cost so far.
  - **Chat:** replies stream as they are written. Every chat command works here.
  - **Logs:** the engine log, refreshed every few seconds.
  - **Output:** the deploy, pause and resume wizards, with live progress.
- **Keys:** **d** deploys a new model, **c** opens a chat (resuming a paused deployment first),
  **p** pauses, **r** resumes, **x** destroys (after asking), **h** shows saved conversations,
  **?** shows every key.
- **`:` command line:** like vim. For example `:deploy Qwen/Qwen2.5-7B-Instruct --context 8192`,
  `:destroy NAME`, `:set deploy.idle_timeout_minutes 20`, `:help`.
- **Quitting** with deployments still billing asks whether to keep them or destroy them all.

Every action is also a command, for scripts and for when you prefer plain output. The old
arrow-key menu is `summon menu`.

The deploy wizard has four steps:

1. **Model.** Search Hugging Face. For GGUF repos, also pick a quantization.
2. **Engine.** The recommended engine is preselected. You also choose the context length.
3. **GPU.** Pick from offers that fit the model. Each shows its price, reliability, download
   speed and an estimate of how long it takes to be ready. Offers are sorted by what the
   first hour really costs: setup time (which bills) plus an hour of chat plus download fees.
   A host that is a little cheaper but takes 30 minutes to download the model ranks below a
   fast one, and hosts too slow for the model are hidden.
4. **Confirm.** Nothing is rented until you say yes.

After the model loads, the chat opens. When you leave, summon asks what to do with the
instance: destroy it (the default), pause it, or keep it running.

### Pause and resume

The slow part of a deploy is usually the host downloading the engine image and the weights.
`summon pause NAME` stops the GPU but keeps the instance's disk. Only the disk bills, a few
cents a day for a small model. `summon resume NAME` (or `summon chat NAME`) starts it again
and skips both downloads.

While it is paused, the GPU is free for someone else to rent. If it is taken when you
resume, summon pauses the instance again and offers to deploy the same model on another
GPU. Interruptible instances can't be paused.

### Racing hosts

How fast a host starts the engine image varies a lot, and now and then a host never starts.
`summon deploy --race 2` rents the next-best host as well, keeps whichever starts first and
destroys the other at once. The extra host bills only for those few minutes plus its image
download fee, usually a few cents (the confirm step shows the estimate). To race on every
deploy, set `summon config set deploy.race_hosts 2`.

## Choosing a model and engine

| Engine | Serves | Pick it when | Runs on |
| --- | --- | --- | --- |
| **vLLM** | safetensors, AWQ, GPTQ, FP8 | default for non-GGUF models | Ampere or newer (RTX 30xx+, A100...) |
| **SGLang** | safetensors, AWQ, GPTQ, FP8 | long multi-turn chats (reuses the conversation prefix) | Ampere or newer |
| **llama.cpp** | GGUF | default for GGUF; cheapest GPUs, fastest start | Pascal or newer (GTX 10xx+) |
| **Ollama** | GGUF (single file, ungated) | you prefer Ollama | Pascal or newer |

Tips:

- **Quantized models are much cheaper and faster to start.** A 32B model is about 65 GB in
  full precision, which takes a long time to download and needs an 80 GB GPU. An AWQ or GGUF
  Q4_K_M version is about 19 GB, downloads 3× faster and fits a 24 GB card.
- **Size before you rent.** `summon models info <repo>` shows the exact size and the VRAM
  needed at each context length.
- **Big models can span several GPUs.** If no single GPU fits, the wizard offers to split the
  model across 2, 4 or 8 GPUs. It only offers counts the model can actually be split into. To
  ask for this directly, use `--gpus N`.

## Costs and safety

You pay Vast.ai by the second from the moment a GPU is rented. summon is built so that nothing
keeps billing without you knowing:

- **Before renting:** the confirm step shows the $/hr price and how many hours your balance
  covers. Offers above `budget.max_dph` ($2/hr by default) are never shown.
- **During the deploy:** summon shows download progress, speed and time left. A stuck download
  stops after 10 minutes, and summon offers another machine. Slow downloads get a warning with
  the cost of waiting.
- **While chatting:** after 30 minutes idle, summon destroys the instance
  (`deploy.idle_timeout_minutes`), or pauses it if `deploy.idle_action` is `pause`.
- **While paused:** only the disk bills. `summon ls` shows its $/hr.
- **If your laptop disappears:** a watchdog on the instance destroys it after 120 minutes
  without contact from summon (`deploy.orphan_timeout_minutes`). It uses the key Vast gives
  that instance, never your account key.
- **Checking spend:** `summon credits` shows your balance, current burn rate and what summon
  has spent. `summon ls` lists everything still running.
- **Other instances:** summon only ever destroys instances it created. They are labelled
  `summon:<name>`.

**Interruptible GPUs** (`summon deploy --interruptible`) cost about 20% less. summon bids
slightly above the minimum price. If someone outbids you, the instance stops mid-chat, and its
disk keeps billing until you run `summon destroy`. Bids are best effort: in testing, two of
three machines were outbid within minutes. If that happens during a deploy, summon moves on
to another machine.

## Chatting

`summon chat [NAME]` opens a chat with a running deployment. Replies stream as Markdown, and
LaTeX math is shown as Unicode (`∫₀³ x² dx = 9`). Conversations are saved locally.

| Command | What it does |
| --- | --- |
| `/new`, `/load <id>`, `/history` | start, continue or list conversations |
| `/system <text>` | set the system prompt |
| `/temp <0-2>`, `/max <n\|auto>` | temperature and maximum tokens per reply (auto, the default: all the room left in the context) |
| `/retry`, `/compact` | regenerate the last reply; drop old turns to free context |
| `/attach <file>`, `/save [n\|all\|reply] [name]` | send a document with your next message; save a file from the last reply (see Files below) |
| `/edit <file> [request]`, `/edit undo\|diff\|done` | change a document by asking; `/save` saves the edited copy (see Editing documents below) |
| `/research <question>` | look up recent papers and answer from them (see Research below) |
| `/mode chat\|transcript\|complete` | how messages reach the model (see Base models below) |
| `/more`, `/stop <text>\|none` | keep writing the last reply; add or clear a stop sequence |
| `/math unicode\|raw` | Unicode math or the raw LaTeX source |
| `/export md\|json [file]` | save the conversation to a file |
| `/cost`, `/model`, `/logs` | session cost; deployment details; engine log |
| `/exit` or Ctrl+D | leave (asks whether to destroy the instance) |

Multi-line input: Esc then Enter, or start and end the message with `"""`. Ctrl+C stops the
reply that is being generated.

### Files

**Documents in:** `/attach report.pdf` reads a file on your computer and sends its text with
your next message. It works for text, code, LaTeX, CSV, JSON, PDF (text, not scanned images)
and Word `.docx` files. You can attach several. `/attach` on its own lists them. In the app,
`/attach` on its own opens a file picker; you can also drag a file onto the terminal to
paste its path. The text goes only to your own deployment, and it counts against the
model's context, so summon warns when a document probably won't fit.

**Files out:** ask for a file and the model writes it in its reply:

```
> write that proof as a LaTeX file
Here it is:
  \documentclass{article} ...
Files in this reply: proof.tex  (/save)
> /save
Saved C:\Users\you\Downloads\summon\proof.tex
```

- `/save` saves the file, or lists them when a reply has several. `/save 2` saves one of
  them, `/save all` saves every one, and `/save reply` saves the whole reply as Markdown.
  Add a name to choose it, for example `/save 2 plot.py`.
- Files go to `Downloads/summon` (`summon config set chat.files_dir PATH` to change it), and
  existing files are never overwritten.
- summon asks the model to name the files it writes. Without a name, it picks one from the
  language (`summon-12-1.tex`).

### Editing documents

`/edit` changes a document for you and gives you the edited copy. It works on LaTeX,
Markdown, text, code and Word (`.docx`) files.

```
> /edit report.docx fix the typos and make the summary shorter
Editing report.docx (42 paragraphs, ~3.1k tokens). Your messages are now change requests.
-Revenue grew 12 percent this quater.
+Revenue grew 12 percent this quarter.
Applied 4 of 4 change(s). /save writes report-edited.docx
> also add a risk about chip prices
...
> /save
Saved C:\Users\you\Downloads\summon\report-edited.docx
```

- While a document is open, every message is a change request, so you can keep asking
  for more. After each reply summon shows what changed. `/edit undo` takes back the last
  change, `/edit diff` shows every change so far, and `/edit done` stops editing. In the
  app, `/edit` on its own opens a file picker.
- The model does not retype the document: it replies with only the passages to change,
  and summon applies them to your file. Everything else stays exactly as it was, and long
  documents do not take minutes to come back. If a change does not match the document,
  summon says which one; `/retry` asks again.
- For a request that changes nearly everything ("reword the whole paper"), the model may
  send the complete new document instead. summon uses it only if it is complete: a
  rewrite that stops before the end is not applied (it would delete the rest), and
  `/more` asks the model to continue it.
- Use a capable instruct model. Small models (around 7B) often cannot follow the edit
  format on long documents; when a reply cannot be applied, summon says why.
- `/save` writes `NAME-edited.ext` to `Downloads/summon`. Your original file is never
  changed.
- Word files keep their styles, headings, lists, tables, images, headers and footers.
  A small change inside a paragraph keeps the formatting of the words around it; a
  paragraph that is mostly rewritten takes the formatting of its first words.
- PDFs and old `.doc` files cannot be edited in place. `/attach` them instead and ask the
  model to write a new version as a file.
- Long documents (over about 2,500 tokens, roughly 4 pages) are edited in parts of about
  1,500 tokens, all sent at once. The server works on them together, so a 6-part paper
  takes about as long as one part, and no reply comes near the context limit. summon
  shows each part's result as it arrives; a part whose reply cannot be used is left as
  it was, and summon says so.
- While editing, the model's step-by-step reasoning is switched off (for models that
  support that, like Qwen3): edits do not need it, and it can fill the context.
- Shorter documents go in one request, which has to fit in the model's context (summon
  checks). Earlier copies in the conversation are replaced by a one-line note.

### Research

A model only knows what it was trained on. `/research` looks papers up first, so it can
answer about recent work:

```
> /research latest papers on mechanistic interpretability
Searching arXiv and Semantic Scholar...
  [1] 2026-11-10 Mechanistic Interpretability Needs a Logic of Inference
  [2] 2026-11-05 Understanding AI from the Inside: ...
  ...
The most recent work focuses on ... [1] ... [2]
```

- summon searches arXiv and Semantic Scholar at the same time, merges papers found by both,
  and sends titles, authors, dates, citation counts and abstracts with your question. The
  model is told to answer from them and cite them as [1], [2]. The numbers match the list,
  and each title is a link (in terminals that support links).
- By default it takes the most relevant papers of the last year, newest first.
  `--cited` takes the most-cited papers of any year (citation counts come from Semantic
  Scholar), and `--n 20` changes how many (default 12, up to 40).
- Your model first turns the question into up to three short search queries in the terms
  researchers use ("a library like SGLang for robots" becomes queries such as
  "vision-language-action model serving"), and summon shows them. Without a chat model
  (base models), summon searches the question's keywords; if too few papers have all of
  them, it takes papers with any of them.
- Semantic Scholar rarely answers without an API key; summon then uses arXiv alone and
  says so. Keys are free ([apply here](https://www.semanticscholar.org/product/api#api-key-form));
  `/research key` stores one in your OS keyring, or set `SEMANTIC_SCHOLAR_API_KEY`.
- The searches run on your computer, not on the GPU instance. Only the paper details go to
  your deployment.
- Only abstracts are sent, not full papers. Use `/attach paper.pdf` to discuss one in depth.

### Base models

A base model is trained to continue text, not to chat. It usually has no chat template, so
the engines' chat API can't format a conversation for it. summon checks this before renting
anything. If a chat-tuned version exists (for example `Mistral-7B-v0.1` →
`Mistral-7B-Instruct-v0.1`), the wizard offers it; for chatting it is the better choice.
`summon models info <repo>` shows whether a repo has a chat template.

If you deploy the base model anyway, the chat uses one of two other modes:

- **transcript** (automatic without a chat template): summon writes the conversation out as
  a script ("User: … / Assistant: …") and the model writes the assistant's next line. It
  works best on 7B+ models.
- **complete** (`/mode complete`): each message is text for the model to continue, such as
  the start of a story, an email or code. `/more` keeps it going.

Both modes use a slightly lower temperature and a repetition penalty, because base models
loop more. `/stop <text>` ends generation at a string you choose, for example `/stop \n\n`.

Every deployment is also an OpenAI-compatible API. `summon tunnel NAME` opens it on
`localhost` and prints the URL and key for other tools.

## Commands

| Command | What it does |
| --- | --- |
| `summon` | the full-screen app |
| `summon menu` | the simple arrow-key menu |
| `summon init [--check]` | set up or check credentials |
| `summon deploy` | the deploy wizard (see the options below) |
| `summon chat [NAME]` | chat with a running deployment |
| `summon ls [--all]` | deployments with status, $/hr and cost so far |
| `summon status [NAME]` | one deployment in detail: download progress and recent log |
| `summon logs [NAME] [-f]` | engine log; `-f` follows it |
| `summon tunnel NAME` | OpenAI-compatible endpoint on localhost |
| `summon pause NAME` | stop the GPU but keep the disk (image + weights); only storage bills |
| `summon resume NAME` | start a paused deployment again, then chat |
| `summon destroy NAME` | destroy the instance and stop billing |
| `summon credits` | balance, burn rate, hours left, spent by summon |
| `summon history list\|show\|export\|delete` | saved conversations |
| `summon models search\|info\|pick` | find and size Hugging Face models |
| `summon gpus search` | browse Vast.ai offers (`--model` sizes the search for you) |
| `summon config show\|get\|set\|path` | settings |
| `summon vast instances\|rent\|destroy\|logs` | low-level Vast.ai control |

Commands that take `NAME` work without it when only one deployment is active.

`summon deploy` options:

| Option | What it does |
| --- | --- |
| `-m, --model REPO` | skip the search |
| `-e, --engine NAME` | vllm, sglang, llamacpp or ollama |
| `--variant Q4_K_M` | GGUF quantization |
| `--context N` | context length in tokens |
| `--gpus N` | split the model across N GPUs |
| `--gpu "RTX 4090"`, `--country US` | filter offers (both repeatable) |
| `--max-price X` | $/hr cap |
| `--offer ID` | rent this offer from `summon gpus search` |
| `--interruptible` | bid for a cheaper GPU that can be stopped |
| `--race N` | rent N hosts (up to 3), keep the first one up, destroy the rest |
| `--keep` | leave the instance running at the end |
| `-y, --yes` | no prompts: cheapest fitting GPU, then a test message, then destroy |

### Scripting

`--yes` runs a deploy with no questions. `--json` on `ls`, `status`, `credits`, `gpus search`,
`models search` and `history list` prints plain JSON:

```bash
summon deploy -m Qwen/Qwen2.5-0.5B-Instruct-GGUF --variant Q4_K_M --yes --keep
summon ls --json | jq -r '.deployments[] | "\(.name) \(.status) \(.instance.cost_so_far)"'
summon credits --json | jq .balance
```

## Settings

`summon config show` lists every setting. `summon config set KEY VALUE` changes one, and the
value `none` restores the default.

| Key | Default | Meaning |
| --- | --- | --- |
| `budget.max_dph` | 2.0 | never show offers above this $/hr |
| `budget.min_balance` | 1.0 | warn below this balance |
| `budget.min_hours` | 0.25 | refuse to rent if your balance lasts less than this |
| `deploy.idle_timeout_minutes` | 30 | destroy after this long idle in chat (0 = never) |
| `deploy.orphan_timeout_minutes` | 120 | on-instance watchdog (0 = off) |
| `deploy.download_stall_minutes` | 10 | a download with no progress for this long is stuck (0 = off) |
| `deploy.max_download_minutes` | 45 | hide hosts whose download would take longer than this, and warn when one does (0 = off) |
| `deploy.race_hosts` | 1 | hosts to rent per deploy, keeping the first one up (1 = no race) |
| `deploy.exclude_countries` | CN | never offer hosts in these countries, comma-separated (`off` = none). Hosts in China often can't reach Hugging Face. `--country` overrides it. |
| `deploy.idle_action` | destroy | what the idle timeout does: `destroy` or `pause` |
| `deploy.destroy_on_exit` | true | make "destroy" the default when chat ends |
| `deploy.default_engine` | - | preselect an engine in the wizard |
| `chat.math` | unicode | `unicode` or `raw` |
| `chat.files_dir` | Downloads/summon | where `/save` writes files |
| `chat.temperature`, `chat.max_tokens`, `chat.system_prompt` | 0.7, - (no cap), - | chat defaults |

Every setting can also come from an environment variable, for example
`SUMMON_BUDGET__MAX_DPH=1.0`. `summon config path` shows where the config file, local
database and secrets are kept.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| "Download the weights" is slow or stuck | The host's network is slow. summon shows the speed, offers another machine after 10 minutes with no progress, and warns when the estimate is long. Pick an offer with a shorter "Ready" time; a quantized model downloads much faster. |
| "Start the engine image" takes long | That host pulls images slowly or is stuck. `--race 2` rents a second host and keeps whichever starts first. |
| "No GPU offers with >= N GB" | Use a shorter `--context`, a quantized model or a higher `--max-price`. If the wizard offers it, split the model across several GPUs. |
| The engine fails while loading | summon shows the reason and the end of the log. Out-of-memory errors mean a smaller context or a bigger GPU. "Not supported" means trying another engine. |
| An interruptible instance stopped | It was probably outbid. Run `summon destroy NAME` to stop the disk billing, then deploy again. |
| `ssh was not found` | Install the OpenSSH client (see What you need). |
| Gated model refused | Accept the licence on the model's Hugging Face page, then run `summon init --check`. |

## Development

Requires uv and Python 3.11+.

```bash
git clone <repo-url> && cd cloud-llm-tool
uv sync                 # create .venv and install dependencies
uv run summon --help    # run the CLI from source
uv run pytest           # tests (no network, no GPUs)
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check
```

[PLAN.md](PLAN.md) has the design: architecture, the engine abstraction, the deploy state
machine and the decisions behind them.
