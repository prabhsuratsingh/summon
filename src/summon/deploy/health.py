"""Readiness checks and a first test request, through the tunnel."""

import time
from dataclasses import dataclass

import httpx


def is_ready(
    http: httpx.Client, base_url: str, *, health_path: str, api_key: str, served_name: str
) -> bool:
    """True when the health endpoint answers 200 and the model is listed."""
    try:
        if http.get(f"{base_url}{health_path}").status_code != 200:
            return False
        r = http.get(f"{base_url}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError:  # tunnel up but engine not listening yet: connection reset
        return False
    if r.status_code != 200:
        return False
    try:
        ids = {m.get("id") for m in r.json().get("data", [])}
    except ValueError:
        return False
    return served_name in ids


def wait_ready(
    http: httpx.Client,
    base_url: str,
    *,
    health_path: str,
    api_key: str,
    served_name: str,
    tries: int = 5,
    delay_s: float = 2.0,
) -> bool:
    """:func:`is_ready`, retried: a freshly opened tunnel can need a moment."""
    for attempt in range(tries):
        if is_ready(
            http, base_url, health_path=health_path, api_key=api_key, served_name=served_name
        ):
            return True
        if attempt + 1 < tries:
            time.sleep(delay_s)
    return False


@dataclass(frozen=True)
class SmokeResult:
    reply: str
    seconds: float
    completion_tokens: int | None

    @property
    def tokens_per_second(self) -> float | None:
        if not self.completion_tokens or self.seconds <= 0:
            return None
        return self.completion_tokens / self.seconds


def smoke_test(
    http: httpx.Client,
    base_url: str,
    *,
    api_key: str,
    served_name: str,
    prompt: str = "Introduce yourself in one short sentence.",
    transcript: bool = False,
) -> SmokeResult:
    """One short reply. ``transcript``: the completion API with a script, for models
    without a chat template (as the chat does in transcript mode)."""
    from summon.chat.session import TRANSCRIPT_STOPS, build_transcript

    started = time.monotonic()
    body: dict[str, object] = {"model": served_name, "max_tokens": 64, "temperature": 0.7}
    if transcript:
        path = "/v1/completions"
        body["prompt"] = build_transcript(None, [{"role": "user", "content": prompt}])
        body["stop"] = list(TRANSCRIPT_STOPS)
    else:
        path = "/v1/chat/completions"
        body["messages"] = [{"role": "user", "content": prompt}]
    r = http.post(
        f"{base_url}{path}",
        headers={"Authorization": f"Bearer {api_key}"},
        json=body,
        timeout=120.0,
    )
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    reply = (choice.get("text") if transcript else choice["message"].get("content")) or ""
    usage = data.get("usage") or {}
    return SmokeResult(
        reply=reply.strip(),
        seconds=time.monotonic() - started,
        completion_tokens=usage.get("completion_tokens"),
    )
