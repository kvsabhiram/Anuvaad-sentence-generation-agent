"""The single Vertex AI client every agent shares.

Authentication is Application Default Credentials -- `gcloud auth
application-default login` on a workstation, or an attached service account in
production -- never an API key. There is deliberately no API-key fallback:
Vertex bills the project named in config, and a silent fallback to a Developer
API key would bill a different account entirely.
"""

from __future__ import annotations

import os
import re
import threading

from google import genai
from google.auth import exceptions as auth_exceptions
from google.genai import types

_lock = threading.Lock()
_clients: dict[tuple[str, str], genai.Client] = {}

# `vertex.project` may be an env reference such as ${GOOGLE_CLOUD_PROJECT}.
_ENV_REF = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")


def resolve_project(value) -> str:
    """The GCP project to bill, from `vertex.project` in the config.

    The config holds either a literal project id/number or an environment
    reference like ``${GOOGLE_CLOUD_PROJECT}`` -- the shipped configs use the
    reference, so no project identifier is ever committed. The variable is read
    from the process environment, falling back to a `.env` file found by
    walking up from the working directory (see `.env.example`).

    An unset project raises DefaultCredentialsError on purpose, not a bare
    RuntimeError: pipeline/retry.py::is_permanent() treats that type as a
    failure no retry can fix, so the run stops at once with this message instead
    of retrying every chunk and finishing "successfully" with all work pending.
    Runs that never reach Vertex (Sarvam-only, judge off) never call this.
    """
    raw = "" if value is None else str(value).strip()
    ref = _ENV_REF.match(raw)
    if raw and not ref:
        return raw
    name = ref.group(1) if ref else "GOOGLE_CLOUD_PROJECT"
    resolved = os.environ.get(name, "").strip()
    if not resolved:
        try:
            from dotenv import find_dotenv, load_dotenv
            load_dotenv(find_dotenv(usecwd=True))
        except ImportError:  # python-dotenv is optional here
            pass
        resolved = os.environ.get(name, "").strip()
    if not resolved:
        raise auth_exceptions.DefaultCredentialsError(
            f"vertex.project is {raw or '(empty)'!r}, which names the environment "
            f"variable {name}, but {name} is not set.\n"
            f"    export {name}=<your-gcp-project-id>      # or put it in .env\n"
            "Vertex AI bills this project; there is deliberately no default."
        )
    return resolved


def check_thinking_level(value, where: str) -> None:
    """The SDK deliberately accepts ANY thinking_level string -- so newer API
    values do not break older SDKs -- and only warns. A config typo would
    therefore reach Vertex as a 400 on the first request. Catch it at startup."""
    if value is None:
        return
    valid = [m for m in types.ThinkingLevel.__members__ if m != "THINKING_LEVEL_UNSPECIFIED"]
    if str(value).upper() not in valid:
        raise ValueError(f"{where}.thinking_level is {value!r}; expected one of {valid}")


def build_thinking_config(cfg: dict, where: str):
    """The ThinkingConfig for a model, or None to leave the model's default.

    Two generations of the same setting are live in this pipeline and they are
    NOT interchangeable:

      thinking_level  LOW/MEDIUM/HIGH, Gemini 3.x only. 
      thinking_budget an integer token allowance, Gemini 2.5 and earlier.
                      0 turns thinking off.

    Sending the wrong one is not a loud error, which is what makes this worth a
    helper. A 2.5 model given no budget thinks by default and bills those tokens
    at the output rate -- AND spends them out of max_output_tokens, so a JSON
    response gets truncated mid-object and the whole chunk is wasted. That is
    exactly what gemini-2.5-flash did on Tier 2: every chunk that hit it burned
    8,192 tokens producing nothing usable.
    """
    level = cfg.get("thinking_level")
    budget = cfg.get("thinking_budget")
    if level is not None and budget is not None:
        raise ValueError(
            f"{where} sets both thinking_level ({level!r}) and thinking_budget ({budget!r}); "
            "they are the Gemini 3.x and 2.5 forms of the same setting -- set one"
        )
    if level is not None:
        check_thinking_level(level, where)
        return types.ThinkingConfig(thinking_level=level)
    if budget is not None:
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
            raise ValueError(
                f"{where}.thinking_budget is {budget!r}; expected a non-negative integer "
                "(0 disables thinking)"
            )
        return types.ThinkingConfig(thinking_budget=budget)
    return None


def get_client(config: dict) -> genai.Client:
    """Built once per (project, location) and shared across worker threads."""
    vertex_cfg = config["vertex"]
    timeout_ms = int(config["execution"]["request_timeout_seconds"] * 1000)
    key = (resolve_project(vertex_cfg.get("project")), str(vertex_cfg["location"]))
    with _lock:
        client = _clients.get(key)
        if client is None:
            client = genai.Client(
                vertexai=True,
                project=key[0],
                location=key[1],
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            _clients[key] = client
        return client


# Finish reasons that mean the model REFUSED this input. A refusal depends on the
# input, so asking again returns the same refusal: callers treat it as the
# model's real answer. Any other empty response -- STOP or OTHER with no parts,
# no candidates at all -- is a glitch worth retrying.
_BLOCK_FINISH_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "LANGUAGE",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
})


# A response the model was still writing when it hit max_output_tokens. The SDK
# returns the PARTIAL text rather than raising, so `response.text` is non-empty
# and looks like a real answer -- but it is cut mid-JSON and will not parse.
#
# That distinction matters because of who pays for it. A parse failure is
# indistinguishable, downstream, from "the model answered and omitted these
# sentences", so every sentence in the chunk is charged an attempt for what is
# really a configuration problem. Raising instead sends it through the retry
# path, and a chunk that never recovers is yielded as a failed call, which costs
# no sentence an attempt.
_TRUNCATION_FINISH_REASONS = frozenset({"MAX_TOKENS"})


def _enum_name(value) -> str | None:
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


def block_reason(response) -> str | None:
    """Why the model refused to answer, or None if the response was not a block."""
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        return f"prompt blocked: {_enum_name(feedback.block_reason)}"
    for candidate in getattr(response, "candidates", None) or []:
        reason = _enum_name(getattr(candidate, "finish_reason", None))
        if reason in _BLOCK_FINISH_REASONS:
            return f"response blocked: {reason}"
    return None


def truncation_reason(response) -> str | None:
    """Why the response is cut short, or None if it is complete.

    Checked BEFORE parsing, because a truncated response arrives as valid-looking
    partial text. See _TRUNCATION_FINISH_REASONS for why it must not be treated
    as the model's answer.
    """
    for candidate in getattr(response, "candidates", None) or []:
        reason = _enum_name(getattr(candidate, "finish_reason", None))
        if reason in _TRUNCATION_FINISH_REASONS:
            return f"response truncated: {reason} (raise max_output_tokens or lower the chunk size)"
    return None
