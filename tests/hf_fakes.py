"""Fake Hugging Face objects shaped like huggingface_hub's ModelInfo (attributes only)."""

import json
from types import SimpleNamespace
from typing import Any

import httpx
import httpx2
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

QWEN_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "hidden_size": 3584,
    "max_position_embeddings": 32768,
}


def model_info(
    repo_id: str,
    *,
    files: list[tuple[str, int]] | None = None,
    params: int | None = 7_615_616_512,
    dtypes: dict[str, int] | None = None,
    gguf: dict[str, Any] | None = None,
    gated: bool | str = False,
    tags: list[str] | None = None,
    base_model: str | None = None,
    downloads: int = 1000,
    pipeline_tag: str | None = "text-generation",
    no_safetensors_summary: bool = False,
) -> SimpleNamespace:
    safetensors = None
    if gguf is None and params is not None and not no_safetensors_summary:
        safetensors = SimpleNamespace(total=params, parameters=dtypes or {"BF16": params})
    card: dict[str, Any] = {"license": "apache-2.0"}
    if base_model:
        card["base_model"] = base_model
    return SimpleNamespace(
        id=repo_id,
        tags=tags or ["safetensors", "text-generation", "conversational"],
        safetensors=safetensors,
        gguf=gguf,
        gated=gated,
        downloads=downloads,
        likes=10,
        last_modified=None,
        siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in (files or [])],
        card_data=card,
        pipeline_tag=pipeline_tag,
    )


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("GET", "https://huggingface.co/api"))


class FakeHfApi:
    def __init__(
        self,
        infos: dict[str, SimpleNamespace] | None = None,
        *,
        listing: list[SimpleNamespace] | None = None,
        no_access: set[str] | None = None,
    ) -> None:
        self.infos = infos or {}
        self.listing = listing or []
        self.no_access = no_access or set()
        self.list_calls: list[dict[str, Any]] = []

    def list_models(self, **kwargs: Any) -> list[SimpleNamespace]:
        self.list_calls.append(kwargs)
        return self.listing

    def model_info(self, repo_id: str, files_metadata: bool = False) -> SimpleNamespace:
        if repo_id not in self.infos:
            raise RepositoryNotFoundError("not found", response=_response(404))
        return self.infos[repo_id]

    def auth_check(self, repo_id: str, token: str | None = None) -> None:
        if repo_id in self.no_access:
            raise GatedRepoError("gated", response=_response(403))


def config_transport(configs: dict[str, dict[str, Any]]) -> httpx.Client:
    """An httpx client serving ``<repo>/resolve/main/config.json`` from a dict; else 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.strip("/")
        repo = path.removesuffix("/resolve/main/config.json")
        if repo in configs:
            return httpx.Response(200, content=json.dumps(configs[repo]))
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))
