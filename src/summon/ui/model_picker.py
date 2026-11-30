"""Interactive model selection: search -> pick -> (GGUF variant) -> access check -> confirm.

Used by ``summon models pick`` now and by the deploy wizard (step 1) in Phase 4.
"""

from collections.abc import Callable
from dataclasses import dataclass

from rich.console import Console

from summon.hub import client
from summon.hub.inspect import Access, GgufVariant, ModelDetails, inspect_model
from summon.hub.search import ModelSummary, search_models
from summon.sizing import default_context
from summon.ui import tables
from summon.ui.prompts import Prompter

SearchFn = Callable[[str], list[ModelSummary]]
InspectFn = Callable[[str], ModelDetails]

_AGAIN = "__search_again__"
_RECHECK = "__recheck__"
_OTHER = "__other__"


@dataclass(frozen=True)
class ModelSelection:
    details: ModelDetails
    variant: GgufVariant | None  # set for GGUF models

    @property
    def repo_id(self) -> str:
        return self.details.repo_id

    @property
    def weights_bytes(self) -> int:
        if self.variant is not None:
            return self.variant.size_bytes
        return self.details.weights_bytes or 0


def _looks_like_repo_id(text: str) -> bool:
    return text.count("/") == 1 and " " not in text and not text.startswith("/")


def choose_variant(prompter: Prompter, details: ModelDetails) -> GgufVariant:
    """Ask which GGUF quantization to use (Q4_K_M preselected when present)."""
    ctx = default_context(details.max_context, cap=8192)
    default = details.default_variant()
    choices = [
        (tables.variant_choice_label(v, details, ctx), v.label) for v in details.gguf_variants
    ]
    label = prompter.select(
        "Which quantization? (smaller = less VRAM, lower quality; Q4_K_M is the usual pick)",
        choices,
        default=default.label if default else None,
    )
    return details.variant(label)


def pick_model(
    console: Console,
    prompter: Prompter,
    *,
    search: SearchFn = search_models,
    inspect: InspectFn = inspect_model,
) -> ModelSelection:
    while True:
        query = prompter.text("Search models (e.g. 'qwen 7b', 'llama gguf', or org/repo):").strip()
        if _looks_like_repo_id(query):
            repo_id: str | None = query
        else:
            with console.status("Searching Hugging Face..."):
                results = search(query)
            if not results:
                console.print(
                    "[yellow]No matching models.[/] Try a broader search, or type the exact "
                    "org/repo from huggingface.co."
                )
                continue
            choices = [(tables.model_choice_label(s), s.repo_id) for s in results]
            choices.append(("<- Search again", _AGAIN))
            message = "Pick a model:"
            if any(s.likely_base for s in results):
                message += (
                    "   (base) = probably a base model: it continues text rather than chats; "
                    "its Instruct version chats better"
                )
            picked = prompter.select(message, choices)
            repo_id = None if picked == _AGAIN else picked
        if repo_id is None:
            continue

        selection = _confirm_model(console, prompter, repo_id, inspect)
        if selection is not None:
            return selection


def _confirm_model(
    console: Console, prompter: Prompter, repo_id: str, inspect: InspectFn
) -> ModelSelection | None:
    while True:
        with console.status(f"Inspecting {repo_id}..."):
            details = inspect(repo_id)
        if details.unsupported:
            console.print(f"[red]{repo_id} cannot be served:[/] {details.unsupported}.")
            return None
        if details.access is Access.OK:
            break
        if details.access is Access.NEEDS_TOKEN:
            console.print(
                f"[yellow]{repo_id} is gated.[/] Add a Hugging Face token with `summon init`, "
                f"then accept the licence at {client.repo_url(repo_id)}"
            )
            return None
        console.print(
            f"[yellow]{repo_id} is gated.[/] Open {client.repo_url(repo_id)} while logged in, "
            "accept the licence (approval can take minutes to hours), then check again."
        )
        choice = prompter.select(
            "What next?",
            [("I've accepted it - check again", _RECHECK), ("Pick another model", _OTHER)],
        )
        if choice == _OTHER:
            return None

    variant: GgufVariant | None = None
    if details.fmt == "gguf":
        if not details.gguf_variants:
            console.print(f"[red]No usable GGUF files found in {repo_id}.[/]")
            return None
        variant = choose_variant(prompter, details)

    console.print(tables.details_view(details, variant))
    if prompter.confirm(f"Use {repo_id}{f' ({variant.label})' if variant else ''}?", default=True):
        return ModelSelection(details=details, variant=variant)
    return None
