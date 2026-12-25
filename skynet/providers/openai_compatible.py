from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from urllib import error, request
from urllib.parse import urlparse

from skynet.core.models import ModelTurn, ToolCall
from skynet.core.proxy import HAS_SOCKS as _HAS_SOCKS
from skynet.core.proxy import SOCKS4 as _SOCKS4
from skynet.core.proxy import SOCKS5 as _SOCKS5
from skynet.core.proxy import socks_opener
from skynet.core.time import utc_datetime_now
from skynet.providers.errors import ProviderError, tool_arguments
from skynet.providers.provider import Message, ToolSchema

log = logging.getLogger("skynet.providers.openai_compatible")


@dataclass(slots=True)
class OpenAICompatibleProvider:
    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 600.0
    max_output_tokens: int | None = None
    reject_reasoning_leakage: bool = False
    temperature: float | None = None
    top_p: float | None = None
    proxy_url: str | None = None
    cooldown_overrides: dict[int, float] | None = None
    network_cooldown_seconds: float = 2.0
    default_headers: dict[str, str] | None = None
    # Endpoint-specific body fields merged into the payload verbatim (e.g.
    # Z.AI's ``thinking`` switch). Absent means the endpoint's own default.
    extra_body: dict[str, Any] | None = None

    accepts_timeout_override = True
    # Probed against the NVIDIA NIM ring 2026-10-19: both the named form and "required" answer
    # 200 with a tool call, so the closing turn can be forced to be a call rather than prose.
    accepts_tool_choice = True

    def _urlopen(self, req: request.Request, timeout: float) -> Any:
        """Open one request through this provider's own proxy route, if any.

        An http(s) proxy rides a ProxyHandler; a SOCKS proxy rides connection
        classes that dial through it. Nothing is patched process-wide, so two
        providers with different proxies answer independently.
        """
        if not self.proxy_url:
            return request.urlopen(req, timeout=timeout)
        parsed = urlparse(self.proxy_url)
        if parsed.scheme in {"http", "https"}:
            opener = request.build_opener(request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url}))
            return opener.open(req, timeout=timeout)
        if not _HAS_SOCKS:
            raise ProviderError(
                f"{self.name} proxy configured but pysocks is not installed",
                category="configuration",
                retryable=False,
                provider=self.name,
                model=self.model,
            )
        socks_type = _SOCKS4 if parsed.scheme == "socks4" else _SOCKS5
        proxy_host = parsed.hostname or "127.0.0.1"
        # No Tor default any more: an explicit proxy URL normally carries its
        # port, and the conventional SOCKS default (1080) is the neutral
        # fallback when it does not.
        proxy_port = parsed.port or 1080
        return socks_opener(socks_type, proxy_host, proxy_port).open(req, timeout=timeout)

    def health_probe(self) -> dict[str, object]:
        url = f"{self.base_url.rstrip('/')}/models"
        headers = {"Accept": "application/json", **(self.default_headers or {})}
        if self.api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            with self._urlopen(request.Request(url, headers=headers), timeout=5.0) as response:
                return {"ok": 200 <= response.status < 300, "provider": self.name, "model": self.model, "endpoint": url, "hostname": urlparse(url).hostname, "proxy": self.proxy_url}
        except error.HTTPError as exc:
            return {"ok": False, "provider": self.name, "model": self.model, "endpoint": url, "http_status": exc.code, "proxy": self.proxy_url}
        except (error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "provider": self.name, "model": self.model, "endpoint": url, "error": str(exc)[:500], "proxy": self.proxy_url}

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        tools: Sequence[ToolSchema] = (),
        timeout_seconds: float | None = None,
        tool_choice: dict[str, Any] | None = None,
    ) -> ModelTurn:
        effective_max_tokens = min(max_tokens, self.max_output_tokens) if self.max_output_tokens else max_tokens
        if self.max_output_tokens and max_tokens > self.max_output_tokens:
            # The clamp is invisible in the payload, so a provider ceiling lower
            # than the requested budget used to be undiagnosable from outside.
            # Log the gap here; the transport still records both numbers in
            # ``fallback_selected``.
            log.warning("%s output ceiling clamps %s -> %s tokens", self.name, max_tokens, effective_max_tokens)
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages), "max_tokens": effective_max_tokens, "stream": False}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if tools:
            payload["tools"] = list(tools)
        if tool_choice is not None and tools:
            # Only meaningful with tools on the request; a server that refuses the field fails the
            # call instead of quietly answering in prose, which is the point of asking for it.
            payload["tool_choice"] = tool_choice
        if self.extra_body:
            payload.update(self.extra_body)
        headers = {"Content-Type": "application/json", "Accept": "application/json", **(self.default_headers or {})}
        if self.api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = request.Request(f"{self.base_url.rstrip('/')}/chat/completions", data=json.dumps(payload).encode(), headers=headers, method="POST")
        try:
            with self._urlopen(req, timeout=timeout_seconds or self.timeout_seconds) as response:
                data = json.load(response)
        except error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise ProviderError(f"{self.name} request failed: {exc}", category="network", retryable=True, cooldown_seconds=self.network_cooldown_seconds, provider=self.name, model=self.model) from exc
        return self._parse(data)

    def _http_error(self, exc: error.HTTPError, *, label: str | None = None) -> ProviderError:
        """Build the classified ProviderError for an HTTP failure response.

        Shared by the plain and the streaming transports so status
        classification, ``Retry-After`` handling and cooldown overrides stay in
        one place instead of drifting between the two.
        """
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
        except OSError:
            detail = "response body unavailable"
        category, retryable, cooldown = self._classify_status(exc.code, detail)
        # ``cooldown_explicit`` marks a wait the PROVIDER stated, so the
        # patient cycle honours it even when it is shorter than its own
        # 5-minute block. A spent quota body or a ``Retry-After`` header is
        # the provider's word; a category default is only our estimate and an
        # operator override must not be shortened by it.
        explicit = category == "quota"
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None:
            cooldown, explicit = retry_after, True
        elif self.cooldown_overrides and exc.code in self.cooldown_overrides:
            # An override may lengthen a short cooldown, but it must not
            # shorten a computed one (e.g. quota-until-midnight).
            cooldown = max(cooldown, self.cooldown_overrides[exc.code])
        prefix = label or self.name
        return ProviderError(
            f"{prefix} request failed: HTTP {exc.code}: {detail}",
            category=category,
            retryable=retryable,
            cooldown_seconds=cooldown,
            cooldown_explicit=explicit,
            provider=self.name,
            model=self.model,
            http_status=exc.code,
        )

    def _parse(self, data: dict[str, Any]) -> ModelTurn:
        usage_info = _usage_fields(data.get("usage"))
        try:
            choice = data["choices"][0]
            message = choice["message"]
            # ``or []``, not a default: Mistral-shaped replies carry an explicit
            # ``"tool_calls": null``, and iterating None turned every Mistral
            # turn into an ``invalid_response`` (measured live 2026-09-27, both
            # rungs, before the key was trusted end-to-end).
            calls = [ToolCall(tool_name=item["function"]["name"], arguments=tool_arguments(json.loads(item["function"].get("arguments", "{}"))), call_id=item.get("id", "")) for item in (message.get("tool_calls") or [])]
            text = _content_text(message.get("content"))
            reasoning_content = message.get("reasoning_content") or ""
            if not isinstance(reasoning_content, str):
                reasoning_content = ""
            finish_reason = choice.get("finish_reason")
            if finish_reason == "error":
                # A 200 whose generation Mistral aborted carries
                # ``finish_reason="error"`` with whatever partial text it had
                # (measured 2026-09-27: a degenerate repetition was cut at ~200
                # tokens). Accepting it hands the loop a truncated reply, so it is
                # a provider-local quality failure like the empty ``length`` stop.
                raise ProviderError(
                    f"{self.name} aborted the generation (finish_reason=error)",
                    category="response_quality",
                    retryable=True,
                    cooldown_seconds=2.0,
                    provider=self.name,
                    model=self.model,
                    usage=usage_info,
                )
            if finish_reason in {"length", "model_length"} and not text.strip() and not calls:
                # A cut-off reply with nothing visible is a provider failure, not
                # an answer: returning it as a success is what let the
                # output ceiling freeze the planner for seven hours.
                # A ``length`` stop with visible text is a long but real answer
                # and stays valid.
                raise ProviderError(
                    f"{self.name} stopped at the output ceiling with no visible content",
                    category="response_quality",
                    retryable=True,
                    cooldown_seconds=2.0,
                    provider=self.name,
                    model=self.model,
                    usage=usage_info,
                )
            if self.reject_reasoning_leakage and not calls and _looks_like_reasoning_leak(text, reasoning_content):
                raise ProviderError(
                    f"{self.name} returned reasoning leakage instead of a final response",
                    category="response_quality",
                    retryable=True,
                    cooldown_seconds=2.0,
                    provider=self.name,
                    model=self.model,
                    usage=usage_info,
                )
            return ModelTurn(
                text=text, reasoning_content=reasoning_content,
                tool_calls=calls, usage_tokens=int(usage_info["total_tokens"]), prompt_tokens=int(usage_info["prompt_tokens"]),
                completion_tokens=int(usage_info["completion_tokens"]),
                cached_tokens=int(usage_info["cached_tokens"]),
                cost_usd=float(usage_info["cost_usd"]),
                finish_reason=_as_finish_reason(finish_reason),
            )
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"{self.name} returned an unsupported response",
                category="invalid_response",
                provider=self.name,
                model=self.model,
                usage=usage_info,
            ) from exc

    @staticmethod
    def _classify_status(status: int, detail: str = "") -> tuple[str, bool, float]:
        if status in {402, 429} and _is_quota_exhausted(detail):
            # A spent allowance is not a minute-long rate limit: cool the key
            # (and the provider) until the next UTC day instead of hammering it.
            return "quota", True, _seconds_until_next_utc_day()
        if status == 402:
            # A 402 is the key saying it cannot PAY for this request: a spent
            # balance, not a broken payload. Measured live 2026-10-16: openrouter
            # answers 402 with ``{"error":{"message":"Недостаточно средств"}}``,
            # which carries no quota marker, so the rung fell through to
            # ``invalid_request`` -- and ``fallback._is_fatal`` aborts the WHOLE
            # chain on that category. One empty wallet thus killed the free tail
            # standing behind it: ten runs in forty minutes died at zero steps
            # (``needs_recovery``), the paid rung counting 43 strikes. A balance is
            # a property of ONE rung, so billing stays provider-local: skip the
            # rung, cool it long, keep the ladder alive.
            return "billing", False, 0.0
        if status in {401, 403}:
            return "auth", False, 0.0
        if status == 404 and _is_missing_deployment(detail):
            # A model deployment that is not present in THIS account (NVIDIA
            # answers 404 "Function ... Not found for account" / "Specified
            # function in account ... is not found") is a property of one rung,
            # not of the request. It used to classify as invalid_request, which
            # is chain-fatal, so a single missing rung killed every run while
            # the healthy rungs behind it were never tried. Skip the rung, cool
            # it long, keep the ladder alive.
            return "model_missing", False, 0.0
        if status == 429:
            return "rate_limit", True, 60.0
        if status in {408, 500, 502, 503, 504, 529}:
            return "server", True, 10.0
        if status == 451:
            return "unavailable", True, 10.0
        if 500 <= status < 600:
            return "server", True, 10.0
        if status == 400 and _is_prompt_too_long(detail):
            # A prompt above THIS rung's context ceiling is provider-local, not a
            # broken request: the same payload may fit a longer-context rung, so
            # the patient cycle skips this provider instead of aborting the whole
            # chain (see ``fallback._is_fatal``). Measured 2026-09-27: Mistral
            # answers 400 with type ``invalid_request_prompt_too_long`` (code
            # 3059, "Prompt 138892 > 32768 maximum context length"), Z.AI with
            # code 1261 and "Prompt exceeds max length".
            return "prompt_too_long", False, 0.0
        if status == 400 and _is_provider_degraded(detail):
            # The status says "bad request", the body says the rung's deployment
            # is DEGRADED. Rung-local and transient, so the ladder skips it after
            # a long cooldown instead of aborting -- see
            # ``DEGRADED_PROVIDER_COOLDOWN_SECONDS``.
            return "server", True, DEGRADED_PROVIDER_COOLDOWN_SECONDS
        return "invalid_request" if 400 <= status < 500 else "http", False, 0.0


def _retry_after_seconds(exc: error.HTTPError) -> float | None:
    """The provider's own wait hint, when the response carries one.

    Only the numeric (seconds) form of ``Retry-After`` is honoured: the HTTP-date
    form would need clock-skew handling for a value the transport already
    expresses in seconds on every endpoint this chain talks to.
    """
    headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("Retry-After")
    except Exception:
        return None
    if not value:
        return None
    try:
        seconds = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def _content_text(content: Any) -> str:
    """Normalize a chat message ``content`` to plain text.

    A provider may return the content as a string, as ``None``, or as a list of
    content parts (``[{"type": "text", "text": "..."}]``). Falling back on
    ``content or ""`` only covers the falsy cases: a non-empty list is truthy and
    travelled unchanged into ``ModelTurn.text``, where every downstream
    ``text.strip()`` raised ``AttributeError: 'list' object has no attribute
    'strip'``. That is the crash of 2026-10-13 -- the memory loop died on a
    provider reply whose ``content`` was a parts list and the failed cycle began
    the restart storm that ended in systemd's start-limit. Non-text parts
    (images and other payloads) are dropped rather than stringified.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                value = part.get("text")
                if isinstance(value, str):
                    chunks.append(value)
        return "".join(chunks)
    return ""


def _as_finish_reason(value: Any) -> str | None:
    """Normalise a provider stop reason; an absent or malformed one is None."""
    if isinstance(value, str) and value:
        return value
    return None


def _as_int(value: Any) -> int:
    """Parse a token count without ever turning a valid response into an error."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float:
    """Parse a provider-reported cost; missing or malformed is zero."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number > 0 else 0.0


def _usage_fields(raw: Any) -> dict[str, Any]:
    """Normalise a provider ``usage`` block once for both success and error paths."""
    usage = raw if isinstance(raw, dict) else {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    return {
        "prompt_tokens": _as_int(usage.get("prompt_tokens", usage.get("input_tokens", 0))),
        "completion_tokens": _as_int(usage.get("completion_tokens", usage.get("output_tokens", 0))),
        "cached_tokens": _as_int(details.get("cached_tokens", usage.get("cache_read_input_tokens", 0))),
        "total_tokens": _as_int(usage.get("total_tokens", 0)),
        "cost_usd": _as_float(usage.get("cost", 0)),
    }


def _looks_like_reasoning_leak(text: str, reasoning_content: str = "") -> bool:
    # A populated reasoning field is a definitive leak signal. Bare prose such
    # as "We need to fix the bug" is a legitimate answer and must not be
    # rejected, so only explicit chain-of-thought framing is matched in text.
    if reasoning_content.strip():
        return True
    lowered = text.lstrip().lower()
    return (
        " thinking" in lowered
        or "</think>" in lowered
        or lowered.startswith(("analysis:", "chain of thought", "chain-of-thought", "<thinking>"))
    )


_QUOTA_MARKERS = ("usage limit", "usage_limit", "quota", "upgrade for higher limits", "free_tier_limit", "freeusage_limit_error", "free-models-per-day")

#: NVIDIA NIM returns 404 when the configured model/function UUID is absent
#: from THIS account (measured live 2026-12-22):
#: ``Function '<uuid>': Not found for account '<id>'`` and
#: ``Function id '<uuid>' version 'null': Specified function in account '<id>'
#: is not found``. The deployment belongs to one rung, so the ladder must skip
#: it instead of aborting as a broken request.
_MODEL_MISSING_MARKERS = ("not found for account", "specified function in account")


def _is_missing_deployment(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _MODEL_MISSING_MARKERS)

_PROMPT_TOO_LONG_MARKERS = ("prompt_too_long", "exceeds max length", "maximum context length")

#: NVIDIA states a degraded deployment in the BODY of an HTTP 400
#: (``Function id '<uuid>': DEGRADED function cannot be invoked``), which no
#: status-code rule can see. Quoted from the live response, not paraphrased
#: (measured 2026-10-16/17 on the nemotron-3-ultra rung).
_PROVIDER_DEGRADED_MARKERS = ("degraded function cannot be invoked", "function is degraded")

#: How long a rung whose deployment is degraded steps aside. A rollout or a
#: recovery takes minutes, not seconds, and the ladder has other rungs to try --
#: while ``invalid_request`` (the category this body used to land in) is
#: chain-fatal and killed the whole episode on the first rung.
DEGRADED_PROVIDER_COOLDOWN_SECONDS = 300.0


def _is_provider_degraded(detail: str) -> bool:
    """Whether a 400 body says the PROVIDER's deployment is unhealthy.

    ``invalid_request`` is the right verdict for a malformed payload; it is the
    wrong one for a rung whose model deployment is being rolled out, because
    ``fallback._is_fatal`` aborts the whole ladder on that category. Measured
    live: the rung answered this body for hours while the three rungs behind it
    were answering 200, and every run died at zero steps.
    """
    return any(marker in detail.lower() for marker in _PROVIDER_DEGRADED_MARKERS)


def _is_prompt_too_long(detail: str) -> bool:
    """Whether a 400 reports a prompt above the model's context ceiling.

    Both the structured ``type``/``code`` (Mistral 3059) and the raw message
    ("Prompt 138892 > 32768 maximum context length") are checked, because a rung
    may state the limit only in the message text (Z.AI code 1261).
    """
    structured = _structured_error_text(detail)
    return any(marker in f"{structured or ''} {detail}".lower() for marker in _PROMPT_TOO_LONG_MARKERS)


def _has_quota_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _QUOTA_MARKERS)


def _structured_error_text(detail: str) -> str | None:
    """Return ``error.code``/``error.type`` text, or None when absent."""
    try:
        parsed = json.loads(detail)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    error = parsed.get("error")
    if not isinstance(error, dict):
        return None
    fields = [error.get("code"), error.get("type")]
    text = " ".join(str(item) for item in fields if item not in (None, ""))
    return text or None


def _is_quota_exhausted(detail: str) -> bool:
    # A provider may put an ordinary rate-limit code in ``error.code`` and the
    # quota reason in the human message (Particle's
    # ``free-models-per-day-high-balance``), so both the structured fields and
    # the raw body are checked.
    structured = _structured_error_text(detail)
    return _has_quota_marker(detail) or (structured is not None and _has_quota_marker(structured))


def _seconds_until_next_utc_day() -> float:
    now = utc_datetime_now()
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, (tomorrow - now).total_seconds())
