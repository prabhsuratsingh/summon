# summon

Summon open LLMs from Hugging Face onto rented Vast.ai GPUs, served by vLLM, SGLang, Ollama or
llama.cpp, and chat with them from your terminal.

> Status: early development. Working so far: `summon init` (credentials), `summon config`, `summon models search|info|pick`, `summon gpus search`, `summon vast instances|rent|destroy|logs`, `summon deploy` (vLLM, SGLang, llama.cpp, Ollama; GGUF quantizations), `summon ls|destroy|tunnel|logs`, `summon chat` (streaming REPL with Unicode math), `summon history`, `summon credits`, idle auto-destroy and an on-instance safety net. See [PLAN.md](PLAN.md) for the roadmap.

## Install

summon is installed from this git repository (it is not published on PyPI). You need
[uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv tool install git+<repo-url>    # installs the `summon` command globally
summon --help

uv tool upgrade summon            # update to the latest commit
uv tool uninstall summon          # remove
```

To install a specific branch or tag, append it: `git+<repo-url>@v0.1.0`.

## Development

Requires uv and Python 3.11+.

```bash
git clone <repo-url> && cd cloud-llm-tool
uv sync                 # create .venv and install dependencies
uv run summon --help    # run the CLI from source
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check
```
