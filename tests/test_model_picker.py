from conftest import ScriptedPrompter
from rich.console import Console

from summon.hub import inspect as hub_inspect
from summon.hub.inspect import Access, ModelDetails
from summon.hub.search import ModelSummary
from summon.sizing import ArchConfig
from summon.ui.model_picker import pick_model

GB = 1_000_000_000
ARCH = ArchConfig(num_layers=28, num_kv_heads=4, head_dim=128, max_context=32768)


def summary(repo_id: str, fmt: str = "safetensors") -> ModelSummary:
    return ModelSummary(
        repo_id=repo_id,
        downloads=100,
        likes=1,
        gated=False,
        params=7_600_000_000,
        fmt=fmt,  # type: ignore[arg-type]
        quant="GGUF" if fmt == "gguf" else "BF16",
        tags=(),
        last_modified=None,
    )


def details(repo_id: str, *, fmt: str = "safetensors", access: Access = Access.OK) -> ModelDetails:
    variants = (
        hub_inspect.group_gguf([("m-Q4_K_M.gguf", 4 * GB), ("m-Q8_0.gguf", 8 * GB)])
        if fmt == "gguf"
        else []
    )
    return ModelDetails(
        repo_id=repo_id,
        fmt=fmt,  # type: ignore[arg-type]
        quant="GGUF" if fmt == "gguf" else "BF16",
        params=7_600_000_000,
        gated=access is not Access.OK,
        access=access,
        license="apache-2.0",
        base_model=None,
        weights_bytes=None if fmt == "gguf" else 15 * GB,
        gguf_variants=variants,
        arch=ARCH,
        arch_source="config.json",
        max_context=32768,
    )


def console() -> Console:
    return Console(record=True, width=120)


def test_search_pick_confirm() -> None:
    searches: list[str] = []

    def search(q: str) -> list[ModelSummary]:
        searches.append(q)
        return [summary("Qwen/Qwen2.5-7B-Instruct"), summary("other/model")]

    prompter = ScriptedPrompter(["qwen 7b", "Qwen/Qwen2.5-7B-Instruct", True])
    selection = pick_model(console(), prompter, search=search, inspect=lambda r: details(r))
    assert selection.repo_id == "Qwen/Qwen2.5-7B-Instruct"
    assert selection.variant is None
    assert selection.weights_bytes == 15 * GB
    assert searches == ["qwen 7b"]


def test_exact_repo_id_skips_search_and_gguf_asks_variant() -> None:
    def search(q: str) -> list[ModelSummary]:
        raise AssertionError("should not search for an exact repo id")

    prompter = ScriptedPrompter(["bartowski/Qwen-GGUF", "Q8_0", True])
    selection = pick_model(
        console(), prompter, search=search, inspect=lambda r: details(r, fmt="gguf")
    )
    assert selection.variant is not None and selection.variant.label == "Q8_0"
    assert selection.weights_bytes == 8 * GB


def test_empty_results_then_search_again_then_decline_then_accept() -> None:
    calls = {"n": 0}

    def search(q: str) -> list[ModelSummary]:
        calls["n"] += 1
        return [] if q == "zzz" else [summary("a/b-instruct")]

    prompter = ScriptedPrompter(
        [
            "zzz",  # no results
            "abc",
            "__search_again__",
            "abc",
            "a/b-instruct",
            False,  # decline after seeing details
            "abc",
            "a/b-instruct",
            True,
        ]
    )
    selection = pick_model(console(), prompter, search=search, inspect=lambda r: details(r))
    assert selection.repo_id == "a/b-instruct"
    assert calls["n"] == 4


def test_gated_recheck_until_accepted() -> None:
    state = {"checks": 0}

    def inspect(repo: str) -> ModelDetails:
        state["checks"] += 1
        return details(repo, access=Access.OK if state["checks"] >= 2 else Access.NEEDS_ACCEPTANCE)

    out = console()
    prompter = ScriptedPrompter(["meta-llama/Llama-3.1-8B-Instruct", "__recheck__", True])
    selection = pick_model(out, prompter, search=lambda q: [], inspect=inspect)
    assert selection.repo_id == "meta-llama/Llama-3.1-8B-Instruct"
    assert "accept the licence" in out.export_text()


def test_gated_without_token_returns_to_search() -> None:
    out = console()
    prompter = ScriptedPrompter(["meta-llama/Gated", "Qwen/Open", True])

    def inspect(repo: str) -> ModelDetails:
        return details(repo, access=Access.NEEDS_TOKEN if "Gated" in repo else Access.OK)

    selection = pick_model(out, prompter, search=lambda q: [], inspect=inspect)
    assert selection.repo_id == "Qwen/Open"
    assert "summon init" in out.export_text()
