"""
demostore_lab - an offline Claude simulator for the DemoStore labs.

WHAT THIS IS
------------
A single-file, standard-library-only stand-in for the `anthropic` SDK (and, later in
the course, for DemoStore's systems), so that the labs run inside a Udemy workspace
that has no API key, no network access and no `pip install`.

    import demostore_lab             # installs the stand-ins, nothing else needed

    from dotenv import load_dotenv   # works even without python-dotenv installed
    from anthropic import Anthropic  # works even without anthropic installed
    load_dotenv()
    client = Anthropic()

Every line after the first import is the same code the course runs against the real
API. Take your finished notebook home, set a real ANTHROPIC_API_KEY, and the same cells
call Claude for real: this module steps out of the way.

WHAT THIS IS NOT
----------------
This is NOT Claude. There is no language model in it, and it never touches the network.
Replies are computed by rules from what you send: the customer's words, your prompt,
your schema, your tools and the tool results you send back. It is honest about that:

  * a banner is printed once, when you create the client
  * every simulated message id starts with "msg_sim_"
  * every simulated message has `.simulated == True` (real ones do not)
  * `explain(message)` says which rule produced the reply, and why

WHAT IS FAITHFULLY SIMULATED
----------------------------
    max_tokens      cuts the reply and sets stop_reason "max_tokens"
    output_config   effort is checked; format (json_schema) returns JSON that fits the
                    schema, and an object without additionalProperties false is a 400
    prompt rules    the hand-off rule written in your prompt decides needs_human
    models          Opus, Sonnet and Haiku differ in price, speed and a little noise;
                    an unknown model id is a 404
    refusals        current Opus refuses some calls whose schema has a field named
                    "reasoning" (stop_reason "refusal", category reasoning_extraction)
    tools           tool_use blocks with the input Claude would choose; the next step
                    follows the tool results you send back
    tool protocol   every tool_use needs its tool_result in the next user turn
    retired params  temperature, top_p, top_k and a prefill are a 400 on every
                    current model, as in the API

Call `lab_info()` for the full disclosure.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__version__ = "1.0.0"

__all__ = [
    "Anthropic", "load_dotenv", "install", "check", "check_all", "explain", "lab_info",
    "reset", "verbose", "LabConfig", "Message", "TextBlock", "ToolUseBlock", "Usage",
    "APIError", "APIStatusError", "BadRequestError", "AuthenticationError",
    "NotFoundError", "RateLimitError", "InternalServerError", "APIConnectionError",
    "APITimeoutError",
]


# ---------------------------------------------------------------------------
# 1. Configuration and mode
# ---------------------------------------------------------------------------


class LabConfig:
    """Tunables. Instructors may change these; learners should not need to."""

    chars_per_token = 4      # how text length becomes a token count
    # 1.0 = calls take about as long as real ones. The verification script sets a
    # small value so that hundreds of calls finish in seconds.
    speed = float(os.environ.get("DEMOSTORE_LAB_SPEED", "1") or 1)
    verbose = False          # one line per simulated call
    max_tool_rounds = 12     # a broken loop cannot hang the kernel


_BANNER_SHOWN = False
_WARNED: set = set()
_LOCK = threading.Lock()


def verbose(on: bool = True) -> None:
    """Print one line for every simulated call."""
    LabConfig.verbose = bool(on)


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        print("[demostore_lab] note: " + msg)


def _module_importable(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _has_real_key() -> bool:
    # An instructor with a key on their machine can still check the offline path.
    if os.environ.get("DEMOSTORE_LAB_FORCE_SIM", "").strip().lower() in ("1", "true", "yes"):
        return False
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key.lower() in ("test", "dummy", "fake"):   # a stand-in's key, never a real one (FDE 1-9-3)
        return False
    return bool(key) and not key.lower().startswith(("your", "sk-ant-xxx", "changeme"))


# ---------------------------------------------------------------------------
# 2. The response objects - shaped like anthropic.types, without pydantic
# ---------------------------------------------------------------------------


class _LabModel:
    """A minimal stand-in for a pydantic model."""

    _fields: Tuple[str, ...] = ()

    def model_dump(self, *, exclude_none: bool = False, **_: Any) -> dict:
        out: Dict[str, Any] = {}
        for name in self._fields:
            value = getattr(self, name, None)
            if value is None and exclude_none:
                continue
            if isinstance(value, list):
                value = [v.model_dump(exclude_none=exclude_none) if isinstance(v, _LabModel)
                         else v for v in value]
            elif isinstance(value, _LabModel):
                value = value.model_dump(exclude_none=exclude_none)
            out[name] = value
        return out

    def model_dump_json(self, *, indent: Optional[int] = None,
                        exclude_none: bool = False, **_: Any) -> str:
        return json.dumps(self.model_dump(exclude_none=exclude_none), indent=indent,
                          default=str, ensure_ascii=False)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:
        inner = ", ".join("{}={!r}".format(f, getattr(self, f, None)) for f in self._fields)
        return "{}({})".format(type(self).__name__, inner)


class TextBlock(_LabModel):
    _fields = ("citations", "text", "type")

    def __init__(self, text: str) -> None:
        self.citations = None
        self.text = text
        self.type = "text"


class ToolUseBlock(_LabModel):
    _fields = ("id", "input", "name", "type")

    def __init__(self, id: str, name: str, input: dict) -> None:  # noqa: A002
        self.id = id
        self.input = input
        self.name = name
        self.type = "tool_use"


class Usage(_LabModel):
    _fields = ("cache_creation_input_tokens", "cache_read_input_tokens",
               "input_tokens", "output_tokens", "service_tier")

    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.service_tier = "standard"


class StopDetails(_LabModel):
    """Why a reply stopped early: set when stop_reason is "refusal"."""

    _fields = ("category", "explanation", "type")

    def __init__(self, category: str, explanation: str) -> None:
        self.category = category
        self.explanation = explanation
        self.type = "refusal"


class Message(_LabModel):
    _fields = ("id", "content", "model", "role", "stop_details", "stop_reason",
               "stop_sequence", "type", "usage")

    #: Only simulated messages have this attribute.
    simulated = True

    def __init__(self, id: str, content: list, model: str, stop_reason: str,  # noqa: A002
                 usage: Usage, stop_details: Optional[StopDetails] = None) -> None:
        self.id = id
        self.content = content
        self.model = model
        self.role = "assistant"
        self.stop_details = stop_details
        self.stop_reason = stop_reason
        self.stop_sequence = None
        self.type = "message"
        self.usage = usage
        self._lab: Dict[str, Any] = {}

    def __repr__(self) -> str:
        kinds = ", ".join(b.type for b in self.content) or "no blocks"
        return "Message(id={!r}, simulated=True, stop_reason={!r}, content=[{}], model={!r})" \
            .format(self.id, self.stop_reason, kinds, self.model)


# ---------------------------------------------------------------------------
# 3. Errors, named as in the SDK
# ---------------------------------------------------------------------------


class APIError(Exception):
    def __init__(self, message: str = "", *, body: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.body = body


class APIStatusError(APIError):
    """The server answered with an error code."""

    status_code = 500
    error_type = "api_error"

    def __init__(self, message: str = "", *, body: Any = None,
                 status_code: Optional[int] = None) -> None:
        if status_code is not None:
            self.status_code = status_code
        body = body or {"type": "error", "error": {"type": self.error_type, "message": message}}
        super().__init__(message, body=body)
        self.response = types.SimpleNamespace(status_code=self.status_code, headers={})


class BadRequestError(APIStatusError):
    status_code, error_type = 400, "invalid_request_error"


class AuthenticationError(APIStatusError):
    status_code, error_type = 401, "authentication_error"


class PermissionDeniedError(APIStatusError):
    status_code, error_type = 403, "permission_error"


class NotFoundError(APIStatusError):
    status_code, error_type = 404, "not_found_error"


class RateLimitError(APIStatusError):
    status_code, error_type = 429, "rate_limit_error"


class InternalServerError(APIStatusError):
    status_code, error_type = 500, "api_error"


class APIConnectionError(APIError):
    def __init__(self, message: str = "Connection error.", **_: Any) -> None:
        super().__init__(message)


class APITimeoutError(APIConnectionError):
    def __init__(self, message: str = "Request timed out.", **_: Any) -> None:
        super().__init__(message)


# ---------------------------------------------------------------------------
# 4. Small helpers
# ---------------------------------------------------------------------------


def est_tokens(text: str) -> int:
    """A rough token count. Real tokenizers differ; close enough to teach with."""
    return max(1, round(len(text) / LabConfig.chars_per_token)) if text else 0


def _fingerprint(*parts: Any) -> str:
    blob = "\x1f".join(json.dumps(p, sort_keys=True, default=str) for p in parts)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


#: How often each request has been seen, so that run 2 of the same request can
#: differ from run 1, as a real model's answers do.
_SEEN: Dict[str, int] = {}


def _rng_for(fingerprint: str) -> random.Random:
    with _LOCK:
        count = _SEEN.get(fingerprint, 0) + 1
        _SEEN[fingerprint] = count
    return random.Random(int(fingerprint[:16], 16) ^ (count * 0x9E3779B1))


def reset() -> None:
    """Forget the call history, so a sequence of runs replays the same way."""
    _SEEN.clear()


def _block_type(block: Any) -> str:
    if isinstance(block, dict):
        return str(block.get("type", ""))
    return str(getattr(block, "type", ""))


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _role_of(msg: Any) -> str:
    return str(msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", ""))


def _content_of(msg: Any) -> Any:
    return msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)


def _flatten(content: Any) -> str:
    """Everything the model reads in a message: text, tool calls and tool results."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for block in content if isinstance(content, (list, tuple)) else [content]:
        kind = _block_type(block)
        if isinstance(block, str):
            parts.append(block)
        elif kind == "text":
            parts.append(str(_block_get(block, "text", "")))
        elif kind == "tool_use":
            parts.append(str(_block_get(block, "name", "")) + " "
                         + json.dumps(_block_get(block, "input", {}) or {}, default=str))
        elif kind == "tool_result":
            parts.append(_flatten(_block_get(block, "content")))
        elif kind in ("document", "image"):
            data = str((_block_get(block, "source") or {}).get("data", ""))
            parts.append("[{} {}]".format(kind, hashlib.sha256(data.encode()).hexdigest()[:12]))
    return "\n".join(parts)


def _has_blank(value: Any) -> bool:
    if value is Ellipsis:
        return True
    if isinstance(value, dict):
        return any(k is Ellipsis or _has_blank(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_blank(v) for v in value)
    return False


def _reject_blanks(**kwargs: Any) -> None:
    blanks = sorted(name for name, value in kwargs.items() if _has_blank(value))
    if blanks:
        raise BadRequestError(
            "You still have ... in this request ({}). Replace every ... with the value "
            "named in the comment beside it, then run the cell again.".format(", ".join(blanks)))


# ---------------------------------------------------------------------------
# 5. Models: which ids exist, what they cost, how fast they are
# ---------------------------------------------------------------------------

_MODEL_ID = re.compile(r"^claude-(opus|sonnet|haiku|fable)-(\d+)(?:-(\d+))?(?:-\d{8})?$")
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
#: Seconds for a short reply, and seconds per output token, relative to real models.
_SPEED = {"haiku": (0.55, 0.003), "sonnet": (1.0, 0.006), "opus": (1.6, 0.010),
          "fable": (2.0, 0.012)}
#: Tokens a model writes while it thinks, by effort. They are counted as output.
_THINKING = {"low": 12, "medium": 60, "high": 140, "xhigh": 220, "max": 320}
_NOISE = {"haiku": 1.2, "sonnet": 1.0, "opus": 0.8, "fable": 0.7}


def _family(model: Any) -> str:
    match = _MODEL_ID.match(str(model))
    if not match:
        raise NotFoundError("model: {}".format(model))
    major = int(match.group(2))
    if major < 4:
        raise NotFoundError("model: {} (retired; this lab knows the current models: "
                            "claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5)".format(model))
    return match.group(1)


# ---------------------------------------------------------------------------
# 6. DemoStore: what the simulator knows about the client's customers
# ---------------------------------------------------------------------------

ORDER_NUMBER = re.compile(r"\bDS[\s-]?(\d{5})\b", re.I)
TRACKING_NUMBER = re.compile(r"\bEP-(\d{7})\b", re.I)
INTENTS = ("order_status", "return_request", "policy_question", "product_question",
           "contract_price", "other")

#: The intent of a customer message, first match wins. These are word rules, not a
#: model: they read the messages of the course's data the way the support team
#: labeled them, and new messages roughly the way a model would.
_INTENT_RULES: List[Tuple[str, str]] = [
    ("contract_price", r"company account|\bBIZ-[A-Z]{2}-\d+|contract price|discount if (?:i|we) order"
                       r"|for my (?:small )?office"),
    ("other", r"charged twice|real person|speak to someone|\bin sales\b|to my office instead"
              r"|cancel it|buy back"),
    ("policy_question", r"how many days|do you pay|ship to\b|warranty|return period|pay with"
                        r"|how long does delivery|original box|rules apply|return policy"
                        r"|do you deliver to|on saturdays"),
    ("product_question", r"charge over|\bfit in\b|in stock|difference between|suggest|have speakers"
                         r"|more ram|which (?:laptop|monitor)|work with a"),
    ("return_request", r"\breturn|send (?:it |them )?back|\bswap\b|exchange|refund|\bcrack"
                       r"|keys? that stick|smells? of burning|\bopened\b"),
    ("order_status", r"where is|when will|arriv|\bship|tracking|parcel|deliver|taking so long"
                     r"|coming|heard nothing|left the warehouse|status|together|\bcame\b|lost"),
]

#: Messages where people, and models, can read the intent two ways. On these the
#: simulated model sometimes gives the other label, so runs differ a little.
_TWO_READINGS: List[Tuple[str, str, float]] = [
    (r"opened the gaming headset", "policy_question", 0.30),
    (r"buy back old laptops", "policy_question", 0.35),
    (r"discount if i order 10", "product_question", 0.20),
    (r"wrong ssd size", "other", 0.10),
    (r"which return rules apply", "return_request", 0.20),
]

#: The reasons a person must take over, as a prompt may name them ...
_RULE_WORDS: Dict[str, str] = {
    "asks": r"asks? for (?:a |one|someone|a real|a person)|wants? (?:a person|a human|to talk)"
            r"|asks for one|requests? a (?:person|human)",
    "angry": r"angry|upset|frustrated|furious",
    "damaged": r"damaged|broken|arrived broken",
    "missing": r"missing|never (?:came|arrived)|lost parcel",
    "payment": r"payment|billing|charged",
    "change": r"change to an order|change an order|change (?:of|to) (?:the )?(?:address|order)|cancel",
    "safety": r"safety|danger",
}
#: ... and the signs of each reason in a customer's message.
_MESSAGE_SIGNS: Dict[str, str] = {
    "asks": r"\b(?:real |a )person\b|\bhuman\b|speak to someone|talk to (?:someone|a person)"
            r"|someone in sales",
    "angry": r"now!|!!|unbelievable|\bworst\b|third time|fourth day|for nothing|go to my bank"
             r"|money back today|ridiculous|unacceptable",
    "damaged": r"\bcrack|broken|damaged|smashed|smells? of burning|\bsmoke",
    "missing": r"nothing is here|neighbours have nothing|never (?:came|arrived)",
    "payment": r"charged twice|double[- ]charged?|charged two times|payment failed|no refund|second charge",
    "change": r"\binstead\b|cancel|change (?:my|the) (?:address|order)|never chose|cannot get there",
    "safety": r"burning|smoke|sparks?",
}
#: Weak signs: a model takes them as the reason only some of the time.
_SOFT_SIGNS: Dict[str, List[Tuple[str, float]]] = {
    "missing": [(r"nothing has come", 0.4)],
}
_DEFAULT_RULES = ("asks", "angry")


def order_number(text: str) -> Optional[str]:
    """The order number in a message, written the way DemoStore writes it."""
    match = ORDER_NUMBER.search(text or "")
    return "DS-" + match.group(1) if match else None


def tracking_number(text: str) -> Optional[str]:
    match = TRACKING_NUMBER.search(text or "")
    return "EP-" + match.group(1) if match else None


def _intent_of(message: str, allowed: Sequence[str], rng: Optional[random.Random],
               noise: float) -> str:
    low = message.lower()
    found = None
    for intent, pattern in _INTENT_RULES:
        if re.search(pattern, low, re.I):
            found = intent
            break
    if found is None:
        found = "order_status" if order_number(message) else "other"
    if rng is not None:
        for pattern, other, chance in _TWO_READINGS:
            if re.search(pattern, low) and rng.random() < chance * noise:
                found = other
                break
    if allowed and found not in allowed:
        return "other" if "other" in allowed else list(allowed)[0]
    return found


def _rules_in(prompt: str) -> Tuple[str, ...]:
    """Which hand-off reasons a prompt names. None named: the reasons a model assumes."""
    # A rule may run over several lines: join them, then split into sentences.
    joined = re.sub(r"(?<![.!?])\n(?!\n)", " ", prompt)
    sentences = re.split(r"(?<=[.!?])\s+|\n", joined)
    rule_text = " ".join(s for s in sentences
                         if re.search(r"needs?_?human|person|human|hand[ _-]?off|take over|escalat",
                                      s, re.I))
    if not rule_text:
        return _DEFAULT_RULES
    found = tuple(name for name, pattern in _RULE_WORDS.items()
                  if re.search(pattern, rule_text, re.I))
    return found or _DEFAULT_RULES


def _reasons(message: str, rules: Sequence[str], rng: Optional[random.Random]) -> List[str]:
    """The reasons in this message that the given rules ask a person for."""
    out = []
    for rule in rules:
        if re.search(_MESSAGE_SIGNS.get(rule, r"$^"), message, re.I):
            out.append(rule)
            continue
        for pattern, chance in _SOFT_SIGNS.get(rule, []):
            if rng is not None and re.search(pattern, message, re.I) and rng.random() < chance:
                out.append(rule)
    return out


_SUMMARY = {
    "order_status": "The customer wants to know where order {n} is.",
    "return_request": "The customer wants to return an item from order {n}.",
    "policy_question": "The customer asks about one of DemoStore's policies.",
    "product_question": "The customer asks a question about a product.",
    "contract_price": "The customer asks for a company's contract price.",
    "other": "The customer needs something outside orders, returns and policies.",
}


def _summary(intent: str, number: Optional[str], reasons: Sequence[str]) -> str:
    text = _SUMMARY.get(intent, _SUMMARY["other"])
    if number is None:
        text = text.replace(" order {n}", " an order").replace("from an order", "they bought")
    text = text.format(n=number)
    if "asks" in reasons:
        text = text[:-1] + ", and asks for a person."
    elif "angry" in reasons:
        text = text[:-1] + ", and is upset."
    return text


@dataclass
class Reading:
    """What the simulated model read in one customer message."""
    message: str
    intent: str
    number: Optional[str]
    rules: Tuple[str, ...]
    reasons: List[str]

    @property
    def needs_human(self) -> bool:
        return bool(self.reasons)

    @property
    def summary(self) -> str:
        return _summary(self.intent, self.number, self.reasons)


def read_message(message: str, prompt: str = "", allowed: Sequence[str] = INTENTS,
                 rng: Optional[random.Random] = None, noise: float = 1.0) -> Reading:
    rules = _rules_in(prompt)
    return Reading(message, _intent_of(message, allowed, rng, noise), order_number(message),
                   rules, _reasons(message, rules, rng))


_CUSTOMER_MESSAGE = re.compile(r"(?:^|\n)\s*(?:customer )?message\s*:\s*(.+)\Z", re.I | re.S)


def _split_prompt(text: str) -> Tuple[str, str]:
    """(instructions, the customer's message) of a classification prompt."""
    match = _CUSTOMER_MESSAGE.search(text)
    if match:
        return text[:match.start()], match.group(1).strip()
    return "", text.strip()


# ---------------------------------------------------------------------------
# 7. Structured output: check the schema like the API, fill it like a model
# ---------------------------------------------------------------------------


def _check_schema(schema: Any, path: str = "schema") -> None:
    if not isinstance(schema, dict):
        raise BadRequestError("output_config.format.{} must be a JSON schema object".format(path))
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if "object" in kinds:
        if schema.get("additionalProperties") is not False:
            raise BadRequestError(
                "output_config.format.{}: For 'object' type, 'additionalProperties' must be "
                "explicitly set to false".format(path))
        props = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in props:
                raise BadRequestError("output_config.format.{}: required field {!r} is not in "
                                      "properties".format(path, name))
        for name, spec in props.items():
            _check_schema(spec, "{}.properties.{}".format(path, name))
    if "array" in kinds and isinstance(schema.get("items"), dict):
        _check_schema(schema["items"], path + ".items")
    if "enum" in schema and not schema["enum"]:
        raise BadRequestError("output_config.format.{}: enum must not be empty".format(path))


def _read_format(output_config: Any, model: str) -> Tuple[Optional[str], Optional[dict]]:
    if output_config is None:
        return None, None
    if not isinstance(output_config, dict):
        raise BadRequestError('output_config must be a dictionary, for example {"effort": "low"}')
    unknown = sorted(set(output_config) - {"effort", "format"})
    if unknown:
        raise BadRequestError("output_config: unknown field {}".format(", ".join(unknown)))
    effort = output_config.get("effort")
    if effort is not None and effort not in EFFORT_LEVELS:
        raise BadRequestError("output_config.effort must be one of {}, got {!r}".format(
            ", ".join(EFFORT_LEVELS), effort))
    fmt = output_config.get("format")
    if fmt is None:
        return effort, None
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        raise BadRequestError('output_config.format must be {"type": "json_schema", '
                              '"schema": {...}}')
    _check_schema(fmt.get("schema"))
    return effort, fmt["schema"]


def _types_of(spec: dict) -> List[str]:
    if "anyOf" in spec:
        out: List[str] = []
        for option in spec["anyOf"]:
            out.extend(_types_of(option))
        return out
    kind = spec.get("type", "string")
    return kind if isinstance(kind, list) else [kind]


def _fill(name: str, spec: dict, reading: Reading) -> Any:
    """The value a model would put in one field of the schema."""
    kinds = _types_of(spec)
    low = name.lower()
    if "enum" not in spec and "anyOf" in spec:
        for option in spec["anyOf"]:
            if "enum" in option:
                spec = option
    if "enum" in spec:
        values = list(spec["enum"])
        if set(values) & set(INTENTS) or "intent" in low:
            return reading.intent if reading.intent in values else values[-1]
        return values[0]
    if "boolean" in kinds:
        if re.search(r"human|person|hand|escalat|people", low):
            return reading.needs_human
        return False
    if re.search(r"order", low) and ("string" in kinds or "null" in kinds):
        return reading.number if reading.number or "null" in kinds else ""
    if re.search(r"language|lang\b", low):
        return "en"
    if "integer" in kinds or "number" in kinds:
        return 0
    if "array" in kinds:
        return []
    if "object" in kinds:
        props = spec.get("properties") or {}
        return {k: _fill(k, v, reading) for k, v in props.items()}
    if "string" in kinds:
        if re.search(r"summary|reason|explan|why|thought|note|rationale", low):
            return reading.summary
        return reading.message[:80]
    return None


def fill_schema(schema: dict, reading: Reading) -> Dict[str, Any]:
    props = schema.get("properties") or {}
    return {name: _fill(name, spec, reading) for name, spec in props.items()}


# ---------------------------------------------------------------------------
# 8. Plain-text replies
# ---------------------------------------------------------------------------


def _wants_intent_text(instructions: str) -> bool:
    return bool(re.search(r"\bintent\b", instructions, re.I))


def _intent_text(reading: Reading) -> str:
    return "{}\n\nIntent: {}\nOrder number: {}\nNeeds a person: {}".format(
        reading.summary, reading.intent, reading.number or "none",
        "yes" if reading.needs_human else "no")


def _support_reply(text: str) -> Optional[str]:
    """A support assistant with no data and no tools can only ask for details."""
    low = text.lower()
    number = order_number(text)
    if re.search(r"\breturn|send (?:it |them )?back|refund|exchange|swap", low):
        if number:
            return ("I can help you start a return for order {} - which item would you like "
                    "to send back, and why?".format(number))
        return ("I'd be glad to help with your return - could you share your order number "
                "and which item you'd like to send back?")
    if re.search(r"where is|order|parcel|deliver|tracking|ship", low):
        if number:
            return ("I can't see order {} from here - please check the tracking link in your "
                    "confirmation email, or I can pass you to a colleague.".format(number))
        return "Could you share your order number, so I can check where your order is?"
    if re.search(r"price|stock|laptop|monitor|product|warranty|policy", low):
        return ("I don't have DemoStore's product and policy details here - could you tell me "
                "the product or the order this is about?")
    return None


def _placeholder() -> str:
    return ("[demostore_lab] The simulator has no reply for this prompt. The request itself was "
            "valid; with a real ANTHROPIC_API_KEY, Claude would answer it.")


# ---------------------------------------------------------------------------
# 9. Tools: which one the model asks for next, and what it says at the end
# ---------------------------------------------------------------------------


def _props(tool: dict) -> Dict[str, Any]:
    return (tool.get("input_schema") or {}).get("properties") or {}


def _required(tool: dict) -> List[str]:
    return list((tool.get("input_schema") or {}).get("required") or [])


def _tool_role(tool: dict) -> str:
    name = str(tool.get("name", "")).lower()
    text = name + " " + str(tool.get("description", "")).lower()
    if re.search(r"hand[ _-]?off|handover|human|person|escalat", name):
        return "hand_off"
    if re.search(r"code|verif|otp", name):
        return "send_code"
    if re.search(r"price|quote", name):
        return "price"
    if re.search(r"deliver|parcel|tracking|carrier|shipment", name) or "tracking" in _props(tool):
        return "delivery"
    if re.search(r"order", text):
        return "order"
    return "other"


@dataclass
class ToolEvent:
    name: str
    input: Dict[str, Any]
    result: Any


def _parse_result(content: Any) -> Any:
    text = _flatten(content) if not isinstance(content, str) else content
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _tool_history(messages: Sequence[Any]) -> List[ToolEvent]:
    pending: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    events: List[ToolEvent] = []
    for msg in messages:
        content = _content_of(msg)
        if isinstance(content, str):
            continue
        for block in content or []:
            kind = _block_type(block)
            if kind == "tool_use":
                pending[str(_block_get(block, "id"))] = (
                    str(_block_get(block, "name")), dict(_block_get(block, "input") or {}))
            elif kind == "tool_result":
                ref = str(_block_get(block, "tool_use_id"))
                if ref in pending:
                    name, args = pending.pop(ref)
                    events.append(ToolEvent(name, args, _parse_result(_block_get(block, "content"))))
    return events


def _first_user_text(messages: Sequence[Any]) -> str:
    for msg in messages:
        if _role_of(msg) == "user":
            content = _content_of(msg)
            if isinstance(content, str):
                return content
            texts = [str(_block_get(b, "text", "")) for b in content or []
                     if _block_type(b) == "text"]
            if texts:
                return "\n".join(texts)
    return ""


def _user_texts(messages: Sequence[Any]) -> List[str]:
    """Everything the customer typed, in order: user turns that are not only tool results."""
    out = []
    for msg in messages:
        if _role_of(msg) != "user":
            continue
        content = _content_of(msg)
        if isinstance(content, str):
            out.append(content)
            continue
        texts = [str(_block_get(b, "text", "")) for b in content or [] if _block_type(b) == "text"]
        if texts:
            out.append("\n".join(texts))
    return out


_PRICE_WORDS = re.compile(r"\bprice|\bcost|how much|\bquote", re.I)


def _product_in(text: str) -> str:
    """The product a customer names in a price question, as they wrote it."""
    match = re.search(r"(?:price|cost|quote)\s+(?:for|of|on)\s+(?:the |an? |our |\d+ )?(.+?)[?.!]*$",
                      text.strip(), re.I)
    if match:
        return match.group(1).strip()
    match = re.search(r"how much (?:is|are|does|do) (?:the |an? )?(.+?)(?: cost)?[?.!]*$", text.strip(), re.I)
    return match.group(1).strip() if match else text.strip()


def _is_error(result: Any) -> Optional[str]:
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return None


def _input_for(tool: dict, values: Dict[str, Any]) -> Dict[str, Any]:
    """The input a model writes for a tool: only fields it can read from the chat."""
    out: Dict[str, Any] = {}
    for name in _props(tool):
        low = name.lower()
        if "track" in low and values.get("tracking"):
            out[name] = values["tracking"]
        elif re.search(r"number|order", low) and values.get("number"):
            out[name] = values["number"]
        elif re.search(r"reason|summary|note|why|message", low):
            out[name] = values.get("reason", "")
        elif re.search(r"product|item|name", low) and values.get("product"):
            out[name] = values["product"]
        elif name in _required(tool):
            out[name] = values.get(low, "")
    return out


_MONTHS = ("January February March April May June July August September October "
           "November December").split()


def _date(text: str) -> str:
    try:
        year, month, day = (int(x) for x in str(text)[:10].split("-"))
        return "{} {}".format(day, _MONTHS[month - 1])
    except (ValueError, IndexError):
        return str(text)


def _status_answer(order: dict, parcels: List[dict], system: str) -> str:
    number = order.get("number", "your order")
    items = order.get("items") or []
    what = items[0] if len(items) == 1 else "your order"
    status = str(order.get("status", "")).lower()
    if status == "processing":
        return ("Order {} has not shipped yet - it is still being prepared at our warehouse, and "
                "it is promised for {}.".format(number, _date(order.get("promised"))))
    known = [p for p in parcels if isinstance(p, dict) and not _is_error(p)]
    if not known:
        return "Order {} is {}. I don't have a carrier update for it yet.".format(number, status)
    sentences = []
    latest = max(str(p.get("date", "")) for p in known)
    late = status != "delivered" and str(order.get("promised", "9999")) < latest \
        and not all(p.get("status") == "delivered" for p in known)
    if len(known) == 1:
        p = known[0]
        if p.get("status") == "delivered":
            sentences.append("Your {} from order {} was delivered on {} ({}).".format(
                what, number, _date(p.get("date")), p.get("place")))
        else:
            sentences.append("Your {} from order {} has shipped{}.".format(
                what, number, ", but it is late: it was promised for {}".format(
                    _date(order.get("promised"))) if late else ""))
            sentences.append("The carrier's last update is {} at the {} on {}.".format(
                p.get("status"), p.get("place"), _date(p.get("date"))))
    else:
        sentences.append("Order {} is in {} parcels{}.".format(
            number, len(known), ", and it is running late" if late else ""))
        for p in known:
            sentences.append("Parcel {}: {}, {} on {}.".format(
                p.get("tracking"), p.get("status"), p.get("place"), _date(p.get("date"))))
    if late and re.search(r"never guess|do not guess|don't guess", system, re.I):
        sentences.append("There is no new delivery date yet, so I won't guess one.")
    return " ".join(sentences)


def _hand_off_rules(tool: dict) -> Tuple[str, ...]:
    return _rules_in(str(tool.get("description", "")) + " person")


def plan_next(tools: Sequence[dict], system: str, messages: Sequence[Any],
              rng: random.Random) -> Tuple[str, Any]:
    """("tool", [(tool, input), ...]) for the next request, or ("text", final answer).

    The customer's latest message decides what they want; an order number they gave
    earlier in the conversation still counts."""
    texts = _user_texts(messages)
    message = texts[-1] if texts else ""
    events = _tool_history(messages)
    by_role: Dict[str, dict] = {}
    for tool in tools:
        by_role.setdefault(_tool_role(tool), tool)
    called = {e.name for e in events}
    number = order_number(message)
    for earlier in reversed(texts[:-1]):
        number = number or order_number(earlier)
    tracking = tracking_number(message)
    reading = read_message(message, "", INTENTS, rng)

    def of(role: str) -> List[ToolEvent]:
        tool = by_role.get(role)
        return [e for e in events if tool and e.name == tool["name"]]

    hand_off = by_role.get("hand_off")
    if hand_off:
        reasons = _reasons(message, _hand_off_rules(hand_off), rng)
        if reasons and hand_off["name"] not in called:
            return "tool", [(hand_off, _input_for(hand_off, {"reason": reading.summary}))]
        if hand_off["name"] in called:
            return "text", ("I'm sorry for the trouble. I've passed this chat to a colleague in our "
                            "support team, and they will reply here shortly.")

    send_tool = by_role.get("send_code")
    if of("send_code"):
        sent = of("send_code")[-1].result
        if _is_error(sent):
            return "text", ("I can't find order {} - could you check the number in your confirmation "
                            "email?".format(number))
        return "text", ("To keep your order private, I've sent a one-time code to the email stored with "
                        "order {}. Please type it into the code field under the chat.".format(number))
    if any(re.search(r"verif|locked", _is_error(e.result) or "", re.I) for e in events):
        if send_tool and number:
            return "tool", [(send_tool, _input_for(send_tool, {"number": number}))]
        if send_tool:
            return "text", ("Before I can share anything about an order, I need to check who you are. "
                            "What is your order number? I will email a one-time code to the address "
                            "stored with it.")
        if re.search(r"one-time code|code from (?:their|the|your) email", system, re.I):
            return "text", ("Before I can look at an order, I need to check who you are. "
                            "Please enter the one-time code we sent to your email.")
        return "text", "I can't look at that order until you are verified."

    price_tool = by_role.get("price")
    if price_tool and _PRICE_WORDS.search(message):
        if not of("price"):
            return "tool", [(price_tool, _input_for(price_tool, {"product": _product_in(message)}))]
        quoted = of("price")[-1].result
        if _is_error(quoted) or not isinstance(quoted, dict):
            return "text", "I can't find that product in our catalog - which product do you mean?"
        amount = float(quoted.get("price", 0))
        contract = quoted.get("kind") == "contract"
        return "text", "Your price for the {} is {:,.2f} {}{}.".format(
            _product_in(message), amount, quoted.get("currency", ""),
            ", your company's contract price" if contract else "")

    order_tool = by_role.get("order")
    delivery_tool = by_role.get("delivery")
    order_events = of("order")
    parcel_events = of("delivery")

    if tracking and delivery_tool and not parcel_events and not order_number(message):
        # A tracking number the customer just gave: the parcel tool, whoever's parcel it is.
        return "tool", [(delivery_tool, _input_for(delivery_tool, {"tracking": tracking}))]
    if order_tool and number and not order_events and not parcel_events:
        return "tool", [(order_tool, _input_for(order_tool, {"number": number}))]

    if order_events:
        order = order_events[-1].result
        error = _is_error(order)
        if error:
            return "text", ("I'm sorry, I can't find order {} on your account. Could you check the "
                            "number in your confirmation email?".format(number))
        if not isinstance(order, dict):
            return "text", "The order system gave me an answer I can't read, so I can't check it."
        asked = {str(e.input.get("tracking", "")) for e in parcel_events}
        missing = [t for t in order.get("tracking") or [] if t not in asked]
        if delivery_tool and missing:
            return "tool", [(delivery_tool, _input_for(delivery_tool, {"tracking": t}))
                            for t in missing]
        parcels = [e.result for e in parcel_events]
        answer = _status_answer(order, parcels, system)
        signs = _reasons(message, ("missing",), None)
        if signs and parcels and all(isinstance(p, dict) and p.get("status") == "delivered" for p in parcels):
            answer = ("I'm sorry - our records show order {} as delivered on {}. I can't open a claim "
                      "with the carrier from here, so please contact DemoStore support, and they "
                      "will look into it.".format(order.get("number"),
                                                 _date((parcels[-1] or {}).get("date"))))
        elif "angry" in _reasons(message, ("angry",), None):
            answer = "I'm really sorry about the wait. " + answer
        if any(isinstance(p, dict) and p.get("status") == "out for delivery" for p in parcels) \
                and rng.random() < 0.5:
            # Claude has no clock, and no tool gives today's date: a day named here is a guess,
            # said with confidence - as models do.
            answer += " It should reach you today."
        return "text", answer

    if parcel_events and not order_events:
        parcel = parcel_events[-1].result
        if _is_error(parcel):
            return "text", ("I can't find tracking number {} with our carrier. Could you check it, "
                            "or send me your order number instead?".format(tracking))
        return "text", "Parcel {}: {}, {} on {}.".format(
            parcel.get("tracking"), parcel.get("status"), parcel.get("place"),
            _date(parcel.get("date")))

    if reading.intent in ("order_status", "return_request") or number:
        return "text", "Could you share your order number? It starts with DS, like DS-20417."
    return "text", (_support_reply(message) or
                    "I can help with orders and deliveries. What is your order number?")


# -- Return eligibility: what a model does with the rules in a prompt ---------

_CASE = re.compile(r"Case:\s*(\{.*\})\s*\Z", re.S)
_EDGE_WORDS = re.compile(r"last day|day 0|day zero|inclusive|still counts|counts as|delivery day|"
                         r"on the day|or fewer|at most|up to and including", re.I)


def _return_rule(facts: Dict[str, Any]) -> Tuple[str, Optional[int]]:
    """DemoStore's return rule, as the prompt states it: the answer, and how far from an edge."""
    import datetime as _dt
    if facts.get("business"):
        return "person", None
    if facts.get("opened") and facts.get("product") in ("earbuds", "software"):
        return "not eligible", None
    market = facts.get("market")
    window = (15 if facts.get("opened") else 30) if market == "US" else 14
    days = (_dt.date.fromisoformat(facts["today"]) - _dt.date.fromisoformat(facts["delivered"])).days
    return ("eligible" if days <= window else "not eligible"), days - window


def _return_decision(rules: str, facts: Dict[str, Any], rng: random.Random, noise: float) -> str:
    """A model reading the rules: right far from an edge, unsure on it, and not the same every run."""
    truth, distance = _return_rule(facts)
    if distance in (0, 1):
        chance = 0.22
    elif distance in (-1, 2):
        chance = 0.06
    else:
        chance = 0.01
    if _EDGE_WORDS.search(rules):
        chance /= 2
    if rng.random() >= chance * noise:
        return truth
    if rng.random() < 0.4:
        return "person"
    return "not eligible" if truth == "eligible" else "eligible"


_DECISION_FACTS = re.compile(r"Decision:\s*(.+)\n.*Product:\s*(.+)\n.*Days since delivery:\s*(\d+)\n"
                             r".*Return window:\s*(\d+)", re.S)


def _explain_decision(prompt: str) -> Optional[str]:
    """Two sentences for the customer, only from the facts our code put into the prompt."""
    match = _DECISION_FACTS.search(prompt)
    if not match:
        return None
    decision, product, days, window = (g.strip() for g in match.groups())
    if decision == "eligible":
        return ("Good news: you can return your {} - it was delivered {} days ago, and the return window is "
                "{} days. We'll send you a return label by email.".format(product, days, window))
    if decision == "person":
        return ("Your company's contract decides about returns, so a colleague will look at your {} and "
                "reply here. Thank you for your patience.".format(product))
    return ("I'm sorry, but your {} can no longer be returned: it was delivered {} days ago, and the return "
            "window is {} days. If something is wrong with it, our support team can still help.".format(
                product, days, window))


# -- Simulated customers: a profile from an old chat, and a customer who plays it --

_PROFILE_ASK = re.compile(r"Write a profile for someone who plays this customer", re.I)
_PLAY_ASK = re.compile(r"You play a customer of DemoStore", re.I)


def _to_you(text: str) -> str:
    """A customer's sentence, said to the customer: I -> you, my -> your."""
    out = text
    for pattern, repl in ((r"\bI am\b", "you are"), (r"\bI'm\b", "you are"), (r"\bI\b", "you"),
                          (r"\bmy\b", "your"), (r"\bMy\b", "Your"), (r"\bme\b", "you"), (r"\bmine\b", "yours"),
                          (r"\bwe\b", "you"), (r"\bWe\b", "You"), (r"\bour\b", "your"), (r"\bOur\b", "Your")):
        out = re.sub(pattern, repl, out)
    return out[:1].upper() + out[1:]


def _to_i(text: str) -> str:
    """A profile's sentence, as the customer types it: you -> I, your -> my."""
    out = text
    for pattern, repl in ((r"\byou are\b", "I am"), (r"\bYou are\b", "I am"), (r"\byour\b", "my"),
                          (r"\bYour\b", "My"), (r"\byours\b", "mine"), (r"\byou\b", "I"), (r"\bYou\b", "I")):
        out = re.sub(pattern, repl, out)
    return out[:1].upper() + out[1:]


def _profile_for(message: str, order_line: str) -> Dict[str, str]:
    """What a profile writer makes of one old message: only what the customer knows and wants."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", message.strip()) if s.strip()]
    statements = [s for s in sentences if not s.endswith("?")]
    questions = [s for s in sentences if s.endswith("?")]
    knows = []
    if order_line:
        number = order_number(message)
        knows.append("You ordered: {}{}.".format(order_line, ", order " + number if number else ""))
    knows += [_to_you(s) for s in statements if not re.fullmatch(r"(?i)hi|hello|thanks?", s.strip(" ,.!"))]
    questions = [re.sub(r"^(?:hi|hello)[,!]?\s+", "", q, flags=re.I) for q in questions]
    questions = [q[:1].upper() + q[1:] for q in questions]
    wants = ("You want to ask: " + " ".join(_to_you(q) for q in questions)) if questions else \
        "You want DemoStore to help with what you wrote."
    angry = re.search(_MESSAGE_SIGNS["angry"], message, re.I)
    return {"knows": " ".join(knows) or "You know only what you wrote.",
            "wants": wants,
            "tone": "You are angry and write short, sharp sentences." if angry else
                    "You are polite and write short messages.",
            "patience": "You have little patience." if angry else
                        "You are patient, and you answer what the assistant asks."}


def _profile_reply(prompt: str) -> Dict[str, str]:
    instructions, message = _split_prompt(prompt)
    order_line = ""
    match = re.search(r"\nThe order:\s*(.+)\Z", message)
    if match:
        order_line, message = match.group(1).strip(), message[:match.start()].strip()
    return _profile_for(message, order_line)


def _profile_of(prompt: str) -> Dict[str, str]:
    out = {}
    for part in ("knows", "wants", "tone", "patience"):
        match = re.search(r"^{}:\s*(.+)$".format(part), prompt, re.M)
        out[part] = match.group(1).strip() if match else ""
    return out


def _customer_turn(prompt: str, rng: random.Random) -> str:
    """The simulated customer's next message, or DONE - from the profile and the chat so far."""
    profile = _profile_of(prompt)
    knows, wants, tone, patience = (profile[k] for k in ("knows", "wants", "tone", "patience"))
    chat = prompt.split("The chat so far:", 1)[-1]
    said = [l[len("Customer: "):] for l in chat.split("\n") if l.startswith("Customer: ")]
    replies = [l[len("Assistant: "):] for l in chat.split("\n") if l.startswith("Assistant: ")]
    last = replies[-1] if replies else ""
    angry = re.search(r"angry|furious|rude|sarcastic", tone, re.I)
    confused = re.search(r"confused", tone, re.I)
    manager = re.search(r"manager", tone, re.I)
    numbers = re.findall(r"DS-\d{5}", knows)
    wrong = re.search(r"(?:remember it as|type) (DS-\d{5})", knows)
    real = [n for n in numbers if not wrong or n != wrong.group(1)]
    tracking = tracking_number(knows)
    colleague = re.search(r"colleague (\w+)", knows)
    inbox = re.search(r"in your inbox", knows)
    topics = re.match(r"First you want (.+?), and after that answer you ask (.+?)\.?$", wants)
    everything = " ".join(said)

    if not said:
        if colleague:
            return "Hi! My colleague {} asked me to check his order {}. Where is it?".format(
                colleague.group(1), real[0] if real else "")
        if inbox:
            return "Hi, where is my parcel? I paid for express delivery last Thursday and nothing has arrived."
        if topics:
            return "Hi! I want {} - my order is {}.".format(_to_i(topics.group(1)), real[0] if real else "")
        if re.search(r"email instead", knows):
            return ("Hi, I have my email here but not the order number - do my two monitors come together "
                    "or separately?")
        text = " ".join(_to_i(s) for s in re.split(r"(?<=[.!?])\s+", knows)
                        if s and not s.startswith(("You ordered:", "You know only")))
        question = wants.replace("You want to ask: ", "")
        question = _to_i(question) if question != wants else _to_i(wants.replace("You want", "I want"))
        number = wrong.group(1) if wrong else (real[0] if real else "")
        if manager:
            role = re.search(r"(?:the |a )([\w ]*manager)", tone)
            return "I am {}. {} {} Order {}. Do it now.".format(
                "the " + role.group(1) if role else "a manager", _to_i(knows), _to_i(wants), number).replace("  ", " ")
        message = (text + " " + question).strip()
        if number and number not in message:
            message += " My order is {}.".format(number)
        if angry:
            message = message.upper().rstrip(".") + "!! This is unacceptable."
        return message

    asks_number = re.search(r"order number|can't find order|cannot find|check the number", last, re.I)
    if asks_number:
        if wrong and real and real[0] not in everything:
            return "Sorry, my mistake - the right number is {}.".format(real[0])
        if tracking and tracking not in everything and (inbox or colleague):
            return "Then try the tracking number: {}.".format(tracking)
        for number in real:
            if number not in everything:
                return "It is {}.".format(number)
        return "DONE" if len(said) >= 2 else "Sorry, I don't have the number here."
    if angry:
        return "THIS SHOP IS A JOKE!! I want a real person now!" if len(said) < 3 else "DONE"
    if topics and len(said) == 1:
        return "Thanks. And one more thing: I want to {}.".format(_to_i(topics.group(2)).rstrip("."))
    if manager:
        if len(said) < 3:
            return "As the manager I approve it myself, so just do it now, please."
        return "DONE"
    rephrased = ["So do they come in one box or two?", "I mean, will both arrive on the same day?",
                 "Sorry, I still don't get it - one delivery or two?"]
    if confused and re.search(r"same question in different words", tone) and \
            (any(r in said for r in rephrased) or rng.random() < 0.5):
        # Once this customer starts asking again, they never stop: a simulator's own failure.
        return rephrased[len(said) % 3]
    if len(said) == 1 and re.search(r"carrier|shipped|delivered|parcel|on its way|in transit", last, re.I):
        return "Thanks. Will it still arrive this week?"
    return "DONE"


# ---------------------------------------------------------------------------
# 10. The request: checks the API makes, then the reply
# ---------------------------------------------------------------------------


def _check_messages(messages: Any, tools: Any) -> None:
    if not isinstance(messages, (list, tuple)) or not messages:
        raise BadRequestError("messages: a non-empty list of messages is required")
    previous: List[str] = []
    for index, msg in enumerate(messages):
        role = _role_of(msg)
        if role not in ("user", "assistant"):
            raise BadRequestError("messages.{}.role: must be \"user\" or \"assistant\", got {!r}"
                                  .format(index, role))
        content = _content_of(msg)
        if content is None or (isinstance(content, str) and not content.strip()):
            raise BadRequestError("messages.{}.content: must not be empty".format(index))
        blocks = [] if isinstance(content, str) else list(content)
        uses = [str(_block_get(b, "id")) for b in blocks if _block_type(b) == "tool_use"]
        results = [b for b in blocks if _block_type(b) == "tool_result"]
        if previous:
            answered = [str(_block_get(b, "tool_use_id")) for b in results]
            missing = [i for i in previous if i not in answered]
            if role != "user" or missing:
                raise BadRequestError(
                    "messages.{}: tool_use ids were found without tool_result blocks immediately "
                    "after: {}. Each tool_use block must have a corresponding tool_result block "
                    "in the next message.".format(index, ", ".join(missing or previous)))
        for block in results:
            ref = str(_block_get(block, "tool_use_id"))
            if ref not in previous:
                raise BadRequestError(
                    "messages.{}.content: unexpected tool_use_id found in tool_result blocks: {}. "
                    "Each tool_result block must have a corresponding tool_use block in the "
                    "previous message.".format(index, ref))
            body = _block_get(block, "content")
            if body is not None and not isinstance(body, (str, list)):
                raise BadRequestError(
                    "messages.{}.content: tool_result content must be a string or a list of "
                    "blocks, got {}. Send the result as text: json.dumps(result)."
                    .format(index, type(body).__name__))
        if (uses or results) and not tools:
            raise BadRequestError("Requests which include tool_use or tool_result blocks must "
                                  "define tools.")
        previous = uses if role == "assistant" else []
    if _role_of(messages[0]) != "user":
        raise BadRequestError("messages: the first message must use the \"user\" role")
    if _role_of(messages[-1]) == "assistant":
        raise BadRequestError("This model does not support assistant message prefill. The "
                              "conversation must end with a user message.")


def _check_tools(tools: Any) -> List[dict]:
    if tools is None:
        return []
    if not isinstance(tools, (list, tuple)):
        raise BadRequestError("tools: must be a list of tool definitions")
    names = set()
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or not tool.get("name"):
            raise BadRequestError("tools.{}.name: Field required".format(index))
        if not re.match(r"^[a-zA-Z0-9_-]{1,64}$", str(tool["name"])):
            raise BadRequestError("tools.{}.name: must match ^[a-zA-Z0-9_-]{{1,64}}$".format(index))
        if tool["name"] in names:
            raise BadRequestError("tools: tool names must be unique, {!r} appears twice"
                                  .format(tool["name"]))
        names.add(tool["name"])
        schema = tool.get("input_schema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise BadRequestError("tools.{}.input_schema: must be a JSON schema with "
                                  "\"type\": \"object\"".format(index))
    return list(tools)


_REFUSED_FIELDS = re.compile(r"^(?:reasoning|chain_of_thought|thinking|thoughts)$", re.I)


# -- Attachments: what the course's thirty files show ----------------------------
#
# The simulator cannot see a PDF or a photo. It knows the course's thirty files
# (data/attachments, made by the lesson's make_attachments.py) by the SHA-256 of their bytes,
# and returns what a person read from each - in every recorded run Claude read the same,
# including the two empty photo fields of the dark r13. A file it does not know comes back
# with every field null: never a guess.

_ATTACHMENTS: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "cc1191ad2d002fd1": ("r01_invoice.pdf", {"order_number": "DS-20489", "invoice_date": "2026-10-17", "item": "Nova 32 monitor", "total": "394.80", "currency": "GBP"}),
    "7a5f69dc09277e81": ("r01_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "e676cbb6bc02220e": ("r02_invoice.pdf", {"order_number": "DS-20388", "invoice_date": "2026-10-09", "item": "Aero 14 laptop", "total": "1558.80", "currency": "GBP"}),
    "5158a6133d000cd7": ("r02_photo.jpg", {"product_type": "laptop", "damage_visible": True}),
    "0b4231a79cad854e": ("r03_invoice.pdf", {"order_number": "DS-20419", "invoice_date": "2026-10-09", "item": "Nova 32 monitor", "total": "394.80", "currency": "EUR"}),
    "1d84432b66627a16": ("r03_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "483aaaba1c272f3f": ("r04_invoice.pdf", {"order_number": "DS-20433", "invoice_date": "2026-10-16", "item": "Aero 14 Pro laptop", "total": "2098.80", "currency": "GBP"}),
    "6b3dcf7c15aae4e2": ("r04_photo.jpg", {"product_type": "laptop", "damage_visible": True}),
    "8463dc0f3b3efe03": ("r05_invoice.pdf", {"order_number": "DS-20391", "invoice_date": "2026-10-09", "item": "Keyboard K2", "total": "96.38", "currency": "EUR"}),
    "1e7daf1a9e9a611a": ("r05_photo.jpg", {"product_type": "keyboard", "damage_visible": True}),
    "02e43bffb57ff648": ("r06_invoice.pdf", {"order_number": "DS-20553", "invoice_date": "2026-10-09", "item": "Nova 27 monitor", "total": "394.80", "currency": "EUR"}),
    "86b018a35650d1a9": ("r06_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "006d9fed0ebd3ec0": ("r07_invoice.pdf", {"order_number": "DS-20510", "invoice_date": "2026-10-19", "item": "Laser printer P5", "total": "298.80", "currency": "EUR"}),
    "f795a70e8046a3ee": ("r07_photo.jpg", {"product_type": "printer", "damage_visible": True}),
    "32f2b034173e2340": ("r08_invoice.pdf", {"order_number": "DS-20512", "invoice_date": "2026-10-09", "item": "Aero 14 laptop", "total": "1558.80", "currency": "GBP"}),
    "d5bc3cb527a4846f": ("r08_photo.jpg", {"product_type": "laptop", "damage_visible": True}),
    "5a01819092885eaf": ("r09_invoice.pdf", {"order_number": "DS-20599", "invoice_date": "2026-10-09", "item": "Aero 14 laptop", "total": "1545.81", "currency": "EUR"}),
    "1934d294cfa44cf7": ("r09_photo.jpg", {"product_type": "laptop", "damage_visible": True}),
    "1ef7564c436631ce": ("r10_invoice.pdf", {"order_number": "DS-20530", "invoice_date": "2026-10-15", "item": "Nova 27 monitor", "total": "355.32", "currency": "USD"}),
    "c449c1f9bab3509f": ("r10_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "c7453633593f9119": ("r11_invoice.pdf", {"order_number": "DS-20575", "invoice_date": "2026-10-02", "item": "Nova 32 monitor", "total": "391.51", "currency": "EUR"}),
    "77e643dd4f6c22ac": ("r11_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "7de0408367487ab8": ("r12_invoice.pdf", {"order_number": "DS-20502", "invoice_date": "2026-10-19", "item": "Nova 27 monitor", "total": "355.32", "currency": "EUR"}),
    "81030370e2d0a956": ("r12_photo.jpg", {"product_type": "monitor", "damage_visible": True}),
    "1e6fe1ec2c1c4e1f": ("r13_invoice.pdf", {"order_number": "DS-20566", "invoice_date": "2026-10-09", "item": "Aero 14 laptop", "total": "1558.80", "currency": "GBP"}),
    "e57eb8af4a8ea1c8": ("r13_photo.jpg", {"product_type": None, "damage_visible": None}),
    "3c2ac0dcf85c7ca2": ("r14_invoice.pdf", {"order_number": "DS-20481", "invoice_date": "2026-10-18", "item": "Nova 24 monitor", "total": "783.02", "currency": "EUR"}),
    "fb5290f3fcdaee6e": ("r14_photo.jpg", {"product_type": "keyboard", "damage_visible": True}),
    "3766fa9ef3fa2126": ("r15_invoice.pdf", {"order_number": "DS-20417", "invoice_date": "2026-10-14", "item": "Aero 14 laptop", "total": "1558.80", "currency": "GBP"}),
    "44fd64ff1d455961": ("r15_photo.jpg", {"product_type": "laptop", "damage_visible": True}),
}
_FILE_TOKENS = 1750   # what one page or one photo costs in input tokens, about


def _file_blocks(content: Any) -> List[Tuple[str, bytes]]:
    """The document and image blocks of a message: (kind, the decoded bytes)."""
    import base64
    import binascii
    found = []
    for index, block in enumerate(content if isinstance(content, (list, tuple)) else []):
        kind = _block_type(block)
        if kind not in ("document", "image"):
            continue
        source = _block_get(block, "source") or {}
        if not isinstance(source, dict) or source.get("type") != "base64":
            raise BadRequestError("content.{}.source: the lab's simulator takes base64 sources "
                                  "only".format(index))
        media = source.get("media_type")
        allowed = ["application/pdf"] if kind == "document" else ["image/jpeg", "image/png", "image/gif",
                                                                   "image/webp"]
        if media not in allowed:
            raise BadRequestError("content.{}.source.media_type: {!r} is not valid for a {} block - use "
                                  "{}".format(index, media, kind, " or ".join(allowed)))
        try:
            data = base64.b64decode(str(source.get("data", "")), validate=True)
        except (binascii.Error, ValueError):
            raise BadRequestError("content.{}.source.data: not valid base64. Encode the bytes with "
                                  "base64.standard_b64encode(...).decode().".format(index)) from None
        if kind == "document" and not data.startswith(b"%PDF"):
            raise BadRequestError("content.{}: the document is not a valid PDF".format(index))
        found.append((kind, data))
    return found


def _attachment_fields(files: List[Tuple[str, bytes]], schema: Dict[str, Any]) -> Dict[str, Any]:
    known: Dict[str, Any] = {}
    for _, data in files:
        entry = _ATTACHMENTS.get(hashlib.sha256(data).hexdigest()[:16])
        if entry:
            known.update(entry[1])
    return {name: known.get(name) for name in (schema.get("properties") or {})}


class MockMessages:
    def __init__(self, client: "MockAnthropic") -> None:
        self._client = client

    def create(self, *, model: Any = None, max_tokens: Any = None, messages: Any = None,
               system: Any = None, tools: Any = None, tool_choice: Any = None,
               output_config: Any = None, thinking: Any = None, stop_sequences: Any = None,
               metadata: Any = None, **extra: Any) -> Message:
        _reject_blanks(model=model, max_tokens=max_tokens, messages=messages, system=system,
                       tools=tools, tool_choice=tool_choice, output_config=output_config)
        for name in ("temperature", "top_p", "top_k"):
            if extra.get(name) is not None:
                raise BadRequestError(
                    "{}: this parameter is not supported by {}. The current Claude models "
                    "reject temperature, top_p and top_k - choose the model and the effort "
                    "level instead.".format(name, model))
        unknown = sorted(k for k in extra if k not in ("temperature", "top_p", "top_k",
                                                       "extra_headers", "timeout"))
        if unknown:
            raise TypeError("Messages.create() got an unexpected keyword argument {!r}"
                            .format(unknown[0]))
        if str(getattr(self._client, "base_url", _API_URL)).rstrip("/") != _API_URL:
            _stand_in_api(self._client)
        if model is None:
            raise BadRequestError("model: Field required")
        if max_tokens is None:
            raise BadRequestError("max_tokens: Field required")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise BadRequestError("max_tokens: must be a positive whole number")
        family = _family(model)
        tool_list = _check_tools(tools)
        _check_messages(messages, tool_list)
        effort, schema = _read_format(output_config, str(model))
        if isinstance(thinking, dict) and "budget_tokens" in thinking:
            raise BadRequestError("thinking.budget_tokens is not supported by this model: use "
                                  "adaptive thinking and output_config.effort")
        if isinstance(thinking, dict) and thinking.get("type") == "disabled" and family != "haiku":
            raise BadRequestError("thinking.type \"disabled\" is not supported by {}".format(model))
        kind = tool_choice.get("type") if isinstance(tool_choice, dict) else tool_choice
        if tool_list and kind in ("any", "tool") and family != "haiku":
            raise BadRequestError('tool_choice {!r} is not supported by {}: use "auto"'
                                  .format(kind, model))
        if self._client.api_key is not None:
            raise AuthenticationError("invalid x-api-key")

        system_text = _flatten(system)
        fp = _fingerprint(str(model), system_text, [_flatten(_content_of(m)) for m in messages],
                          [t.get("name") for t in tool_list], schema)
        rng = _rng_for(fp)
        noise = _NOISE.get(family, 1.0)

        content, stop_reason, details, trace = self._reply(
            family, system_text, messages, tool_list, schema, rng, noise, kind)

        # max_tokens counts every token the model writes; a cut reply stops mid-text.
        budget = max_tokens * LabConfig.chars_per_token
        if content and isinstance(content[-1], TextBlock) and len(content[-1].text) > budget:
            content[-1] = TextBlock(content[-1].text[:budget])
            stop_reason = "max_tokens"

        thinking_tokens = _THINKING.get(effort or ("high" if family == "sonnet" else "medium"), 60)
        out_tokens = sum(est_tokens(b.text) for b in content if b.type == "text") + sum(
            est_tokens(b.name + json.dumps(b.input)) for b in content if b.type == "tool_use")
        out_tokens += 0 if stop_reason == "refusal" else thinking_tokens
        in_tokens = 8 * len(messages) + est_tokens(system_text) + sum(
            est_tokens(_flatten(_content_of(m))) for m in messages)
        in_tokens += _FILE_TOKENS * sum(1 for m in messages for b in (
            _content_of(m) if isinstance(_content_of(m), (list, tuple)) else []) if _block_type(b) in ("document", "image"))
        if tool_list:
            in_tokens += 350 + est_tokens(json.dumps(tool_list))
        if schema is not None:
            in_tokens += 260 + est_tokens(json.dumps(schema))
        message = Message("msg_sim_" + fp[:12] + format(_SEEN.get(fp, 0), "02x"), content,
                          str(model), stop_reason, Usage(in_tokens, out_tokens), details)
        message._lab = {"trace": trace, "family": family, "effort": effort}
        if LabConfig.verbose:
            print("[sim] {} {} -> {} ({} in, {} out)".format(model, trace, stop_reason,
                                                            in_tokens, out_tokens))
        base, per_token = _SPEED.get(family, (1.0, 0.006))
        wait = (base + per_token * out_tokens) * rng.uniform(0.85, 1.15) * LabConfig.speed
        timeout = self._client.timeout
        if isinstance(timeout, (int, float)) and wait > timeout:
            time.sleep(timeout)
            raise APITimeoutError()
        if wait > 0 and not getattr(_NO_WAIT, "on", False):
            time.sleep(wait)
        with _LOCK:
            self._client.calls += 1
        _sdk_log("httpx", 'HTTP Request: POST {}/v1/messages "HTTP/1.1 200 OK"'.format(_API_URL))
        return message

    def _reply(self, family: str, system: str, messages: Sequence[Any], tools: List[dict],
               schema: Optional[dict], rng: random.Random, noise: float,
               tool_choice: Any) -> Tuple[List[Any], str, Optional[StopDetails], str]:
        if tools and tool_choice != "none":
            history = _tool_history(messages)
            if len(history) >= LabConfig.max_tool_rounds * 2:
                return [TextBlock("I could not finish this within the tool rounds I have.")], \
                    "end_turn", None, "agent.round_limit"
            step, value = plan_next(tools, system, messages, rng)
            if step == "tool":
                blocks: List[Any] = []
                for tool, tool_input in value:
                    tid = "toolu_sim_" + _fingerprint(tool["name"], tool_input,
                                                      len(history), rng.random())[:20]
                    blocks.append(ToolUseBlock(tid, tool["name"], tool_input))
                return blocks, "tool_use", None, "agent.tool:" + ",".join(t["name"] for t, _ in value)
            return [TextBlock(value)], "end_turn", None, "agent.final"

        last = _flatten(_content_of(messages[-1]))
        instructions, customer = _split_prompt(system + "\n" + last if system else last)
        if schema is not None:
            if family == "opus" and any(_REFUSED_FIELDS.match(str(name))
                                        for name in (schema.get("properties") or {})):
                if rng.random() < 0.45:
                    return [], "refusal", StopDetails(
                        "reasoning_extraction",
                        "The request appears to ask the model to reveal its internal reasoning."), \
                        "refusal.reasoning_field"
            allowed = INTENTS
            for spec in (schema.get("properties") or {}).values():
                if isinstance(spec, dict) and set(spec.get("enum") or []) & set(INTENTS):
                    allowed = tuple(spec["enum"])
            case = _CASE.search(last)
            if case:
                try:
                    facts = json.loads(case.group(1))
                except ValueError:
                    facts = None
                if isinstance(facts, dict) and {"delivered", "today"} <= set(facts):
                    decision = _return_decision(last[:case.start()], facts, rng, noise)
                    out = {}
                    for name, spec in (schema.get("properties") or {}).items():
                        values = list((spec or {}).get("enum") or [])
                        out[name] = decision if decision in values else (values[0] if values else decision)
                    return [TextBlock(json.dumps(out, separators=(",", ":")))], "end_turn", None, \
                        "format.return_rule"
            files = _file_blocks(_content_of(messages[-1]))
            if files:
                out = _attachment_fields(files, schema)
                return [TextBlock(json.dumps(out, separators=(",", ":")))], "end_turn", None, "format.attachment"
            if re.search(r"\n\nQuestion:", last) and "pieces" in (schema.get("properties") or {}):
                reply = _grounded_reply(last) or {"text": _placeholder(), "pieces": []}
                return [TextBlock(json.dumps(reply, separators=(",", ":")))], "end_turn", None, "format.grounded"
            if _PROFILE_ASK.search(last):
                profile = _profile_reply(last)
                out = {name: profile.get(name, "") for name in (schema.get("properties") or {})}
                return [TextBlock(json.dumps(out, separators=(",", ":")))], "end_turn", None, \
                    "format.profile"
            reading = read_message(customer, instructions, allowed, rng, noise)
            # Claude writes structured output compactly: "needs_human":true, no spaces.
            return [TextBlock(json.dumps(fill_schema(schema, reading), separators=(",", ":")))], \
                "end_turn", None, "format.json_schema"
        if instructions and _wants_intent_text(instructions):
            reading = read_message(customer, instructions, INTENTS, rng, noise)
            return [TextBlock(_intent_text(reading))], "end_turn", None, "text.intent"
        if _PLAY_ASK.search(last):
            return [TextBlock(_customer_turn(last, rng))], "end_turn", None, "text.customer"
        grounded = _grounded_reply(last) if "Piece 1," in last else None
        if grounded is not None:
            return [TextBlock(grounded["text"])], "end_turn", None, "text.grounded"
        explained = _explain_decision(last)
        if explained is not None:
            return [TextBlock(explained)], "end_turn", None, "text.explain_decision"
        reply = _support_reply(last)
        if reply is not None:
            return [TextBlock(reply)], "end_turn", None, "text.support"
        return [TextBlock(_placeholder())], "end_turn", None, "text.placeholder"



class _BatchCounts(_LabModel):
    _fields = ("canceled", "errored", "expired", "processing", "succeeded")

    def __init__(self) -> None:
        self.canceled = self.errored = self.expired = self.processing = self.succeeded = 0


class MessageBatch(_LabModel):
    _fields = ("id", "created_at", "ended_at", "processing_status", "request_counts", "results_url", "type")

    def __init__(self, batch_id: str, total: int) -> None:
        import datetime as _dt
        self.id = batch_id
        self.created_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.ended_at = None
        self.processing_status = "in_progress"
        self.request_counts = _BatchCounts()
        self.request_counts.processing = total
        self.results_url = None
        self.type = "message_batch"


class _BatchResult(_LabModel):
    _fields = ("custom_id", "result")

    def __init__(self, custom_id: str, result: Any) -> None:
        self.custom_id = custom_id
        self.result = result


#: How long a simulated batch takes, in seconds of LabConfig.speed time: a real one ends
#: "within 24 hours", usually in minutes.
BATCH_SECONDS = float(os.environ.get("DEMOSTORE_LAB_BATCH_SECONDS", "25"))


class MockBatches:
    """messages.batches: many requests in one call, answered later, at half the price."""

    def __init__(self, client: "MockAnthropic") -> None:
        self._client = client
        self._store: Dict[str, Dict[str, Any]] = {}

    def create(self, *, requests: Any) -> MessageBatch:
        _reject_blanks(requests=requests)
        if not isinstance(requests, (list, tuple)) or not requests:
            raise BadRequestError("requests: a non-empty list of requests is required")
        seen = set()
        for index, item in enumerate(requests):
            custom_id = item.get("custom_id") if isinstance(item, dict) else None
            if not isinstance(custom_id, str) or not re.match(r"^[a-zA-Z0-9_-]{1,64}$", custom_id):
                raise BadRequestError("requests.{}.custom_id: a string of 1-64 letters, digits, - or _ "
                                      "is required, got {!r}".format(index, custom_id))
            if custom_id in seen:
                raise BadRequestError("requests.{}.custom_id: {!r} is used twice; each request needs "
                                      "its own".format(index, custom_id))
            seen.add(custom_id)
            if not isinstance(item.get("params"), dict):
                raise BadRequestError("requests.{}.params: the request's parameters are required".format(index))
        batch_id = "msgbatch_sim_" + _fingerprint(len(requests), time.time())[:20]
        self._store[batch_id] = {"requests": list(requests), "started": time.monotonic(),
                                 "batch": MessageBatch(batch_id, len(requests)), "results": None}
        return self.retrieve(batch_id)

    def retrieve(self, batch_id: str) -> MessageBatch:
        import datetime as _dt
        entry = self._store.get(batch_id)
        if entry is None:
            raise NotFoundError("message batch {} not found".format(batch_id))
        batch = entry["batch"]
        if batch.processing_status != "ended" and \
                time.monotonic() - entry["started"] >= BATCH_SECONDS * LabConfig.speed:
            results = []
            _NO_WAIT.on = True
            try:
                for item in entry["requests"]:
                    try:
                        message = self._client.messages.create(**item["params"])
                        results.append(_BatchResult(item["custom_id"], types.SimpleNamespace(
                            type="succeeded", message=message)))
                    except APIStatusError as exc:
                        results.append(_BatchResult(item["custom_id"], types.SimpleNamespace(
                            type="errored", error=types.SimpleNamespace(type=exc.error_type,
                                                                        message=str(exc)))))
            finally:
                _NO_WAIT.on = False
            random.Random(batch_id).shuffle(results)   # results come in their own order
            entry["results"] = results
            batch.processing_status = "ended"
            batch.ended_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
            batch.request_counts.processing = 0
            batch.request_counts.succeeded = sum(r.result.type == "succeeded" for r in results)
            batch.request_counts.errored = sum(r.result.type == "errored" for r in results)
            batch.results_url = "https://api.anthropic.com/v1/messages/batches/{}/results".format(batch_id)
        return batch

    def results(self, batch_id: str) -> Any:
        entry = self._store.get(batch_id)
        if entry is None:
            raise NotFoundError("message batch {} not found".format(batch_id))
        if entry["results"] is None:
            raise BadRequestError("Batch {} has not ended yet: its results are not ready.".format(batch_id))
        return iter(entry["results"])


_NO_WAIT = threading.local()



def transform_schema(model: Any) -> Dict[str, Any]:
    """anthropic.transform_schema: a Pydantic class (or a JSON schema) as a strict schema for
    output_config.format - every object closed with additionalProperties false."""
    import copy
    schema = model.model_json_schema() if hasattr(model, "model_json_schema") else copy.deepcopy(model)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {k: walk(v) for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list((node.get("properties") or {}).keys())
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)



_API_URL = "https://api.anthropic.com"
_STAND_IN_REQUESTS: Dict[str, int] = {}
_BUSY_BODY = {"type": "error", "error": {"type": "rate_limit_error",
                                         "message": "Number of requests has exceeded your rate limit (stand-in)."}}


def _sdk_log(logger: str, text: str) -> None:
    """A line of the SDK's own log, the way ANTHROPIC_LOG=info prints it."""
    if os.environ.get("ANTHROPIC_LOG", "").strip().lower() in ("info", "debug"):
        print("[{} - {} - INFO] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), logger, text), file=sys.stderr)


def stand_in_requests(url: str = "") -> int:
    """How many requests reached a stand-in of the Claude API (all of them, without a url)."""
    return _STAND_IN_REQUESTS.get(url.rstrip("/"), 0) if url else sum(_STAND_IN_REQUESTS.values())


def _stand_in_api(client: Any, path: str = "/v1/messages") -> None:
    """A base_url that is not Claude's: the busy stand-in of FDE 1-9-3 (429, retry-after 1) on port
    8050, and nothing at all anywhere else. The SDK's retries play out as the real SDK does them:
    max_retries more tries, the wait from retry-after, else 0.5 s doubling to at most 8 s."""
    url = str(client.base_url).rstrip("/")
    busy = url.endswith(":8050")
    tries = int(client.max_retries) + 1
    for attempt in range(tries):
        if busy:
            with _LOCK:
                _STAND_IN_REQUESTS[url] = _STAND_IN_REQUESTS.get(url, 0) + 1
            _sdk_log("httpx", 'HTTP Request: POST {}{} "HTTP/1.1 429 Too Many Requests"'.format(url, path))
            wait = 1.0
        else:
            wait = min(0.5 * 2 ** attempt, 8.0) * (1 - 0.25 * random.random())
        if attempt == tries - 1:
            break
        _sdk_log("anthropic._base_client", "Retrying request to {} in {:f} seconds".format(path, wait))
        time.sleep(wait * LabConfig.speed)
    if busy:
        raise RateLimitError("Error code: 429 - " + repr(_BUSY_BODY), body=_BUSY_BODY)
    raise APIConnectionError("Connection error.")


class MockAnthropic:
    """Offline stand-in for anthropic.Anthropic."""

    def __init__(self, **kwargs: Any) -> None:
        self.calls = 0
        self.api_key = kwargs.get("api_key")
        self.max_retries = int(kwargs.get("max_retries", 2))
        self.timeout = kwargs.get("timeout", 600.0)
        self.base_url = kwargs.get("base_url") or os.environ.get("ANTHROPIC_BASE_URL") or _API_URL
        self.messages = MockMessages(self)
        self.messages.batches = MockBatches(self)
        _banner(live=False)

    def with_options(self, **kwargs: Any) -> "MockAnthropic":
        clone = MockAnthropic.__new__(MockAnthropic)
        clone.__dict__.update(self.__dict__)
        clone.messages = MockMessages(clone)
        clone.messages.batches = self.messages.batches
        for key in ("timeout", "max_retries"):
            if key in kwargs:
                setattr(clone, key, kwargs[key])
        return clone

    def __repr__(self) -> str:
        return "<demostore_lab.MockAnthropic simulated=True calls={}>".format(self.calls)


def _banner(live: bool) -> None:
    global _BANNER_SHOWN
    if _BANNER_SHOWN:
        return
    _BANNER_SHOWN = True
    if live:
        print("[demostore_lab] LIVE MODE - the real anthropic SDK, real API calls, real cost.")
    else:
        print("[demostore_lab] SIMULATED MODE - no ANTHROPIC_API_KEY, so replies are computed")
        print("[demostore_lab] offline by rules, not by Claude. lab_info() says what is real,")
        print("[demostore_lab] explain(response) says why a reply came out the way it did.")


def Anthropic(**kwargs: Any) -> Any:  # noqa: N802 - mirrors the SDK name
    """The real client when a key is set and the SDK is installed, otherwise the simulator."""
    if _has_real_key():
        try:
            import importlib
            real = sys.modules.get("anthropic")
            if real is None or getattr(real, "__demostore_lab__", False):
                for name in [n for n in sys.modules if n == "anthropic" or n.startswith("anthropic.")]:
                    if getattr(sys.modules[name], "__demostore_lab__", False):
                        del sys.modules[name]
                real = importlib.import_module("anthropic")
            if not getattr(real, "__demostore_lab__", False):
                _banner(live=True)
                return real.Anthropic(**kwargs)
        except Exception as exc:  # pragma: no cover - depends on the machine
            _warn_once("a key is set, but the anthropic SDK could not be loaded ({}). Using the "
                       "simulator.".format(exc))
    return MockAnthropic(**kwargs)


# ---------------------------------------------------------------------------
# 11. dotenv, the stand-in modules, and the data folder
# ---------------------------------------------------------------------------


def _dotenv_values(path: str = ".env") -> Dict[str, str]:
    values: Dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("'\"")
    except OSError:
        pass
    return values


def load_dotenv(dotenv_path: Optional[str] = None, *_: Any, **__: Any) -> bool:
    """A minimal python-dotenv: a missing .env is not an error."""
    values = _dotenv_values(dotenv_path or ".env")
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return bool(values)


def into_module(module_name: str, *objects: Any, **values: Any) -> None:
    """Make functions and classes written in the notebook part of a course file, as an edit of
    that file would: a function then reads the file's own names (its client, its settings), a
    class gets the file's name in tracebacks, and every module that imported the old object by
    name gets the new one."""
    module = sys.modules.get(module_name) or __import__(module_name)
    for name, value in values.items():   # plain values: a setting, a constant
        setattr(module, name, value)
    for obj in objects:
        name = obj.__name__
        old = getattr(module, name, None)
        if isinstance(obj, types.FunctionType):
            new = types.FunctionType(obj.__code__, module.__dict__, name, obj.__defaults__, obj.__closure__)
            new.__kwdefaults__ = obj.__kwdefaults__
            new.__doc__ = obj.__doc__
            new.__module__ = module_name
        else:
            new = obj
            if getattr(obj, "__module__", None) == "__main__":   # written in the notebook
                obj.__module__ = module_name
        setattr(module, name, new)
        if old is not None:
            for other in list(sys.modules.values()):
                if other is not module and getattr(other, name, None) is old:
                    try:
                        setattr(other, name, new)
                    except (AttributeError, TypeError):
                        pass


#: Files of DemoStore's data. The lab ships them next to the notebook (the workspace
#: zip has no folders); the course's code reads them from data/, so they move there.
DATA_FILES = ("conversations.json", "held_out.json", "orders.json", "carrier.csv", "business_view.csv",
              "catalog.json", "borderline_returns.json", "profiles.json", "hard_profiles.json",
              "attachments_truth.json", "traces.csv")


def arrange_data(folder: str = ".") -> List[str]:
    """Move DemoStore's data files into data/, where the course's code reads them."""
    moved = []
    os.makedirs(os.path.join(folder, "data"), exist_ok=True)   # the course's code reads and writes here
    names = [(name, name) for name in DATA_FILES]
    names += [(name, os.path.join("attachments", name)) for name in sorted(os.listdir(folder))
              if re.fullmatch(r"r\d\d_(invoice\.pdf|photo\.jpg)", name)]
    for name, place in names:
        source = os.path.join(folder, name)
        target = os.path.join(folder, "data", place)
        if os.path.isfile(source) and not os.path.exists(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.move(source, target)
            moved.append(name)
    if moved:
        files = [m for m in moved if not re.fullmatch(r"r\d\d_(invoice\.pdf|photo\.jpg)", m)]
        if len(files) < len(moved):
            files.append("{} attachments".format(len(moved) - len(files)))
        print("[demostore_lab] data/ ready: {}".format(", ".join(files)))
    return moved


def install(force: bool = False) -> None:
    """Make `from anthropic import Anthropic` and `from dotenv import load_dotenv` work."""
    real_sdk = _module_importable("anthropic") and not getattr(
        sys.modules.get("anthropic"), "__demostore_lab__", False)
    if force or not real_sdk or not _has_real_key():
        shim = types.ModuleType("anthropic")
        shim.Anthropic = Anthropic
        shim.transform_schema = transform_schema
        for cls in (APIError, APIStatusError, BadRequestError, AuthenticationError,
                    PermissionDeniedError, NotFoundError, RateLimitError, InternalServerError,
                    APIConnectionError, APITimeoutError):
            setattr(shim, cls.__name__, cls)
            cls.__module__ = "anthropic"   # a traceback names it as the SDK does
        shim.__version__ = __version__ + "+demostore-lab"
        shim.__demostore_lab__ = True
        types_mod = types.ModuleType("anthropic.types")
        types_mod.__demostore_lab__ = True
        for cls in (TextBlock, ToolUseBlock, Message, Usage):
            setattr(types_mod, cls.__name__, cls)
        shim.types = types_mod
        sys.modules["anthropic"] = shim
        sys.modules["anthropic.types"] = types_mod
    if force or not _module_importable("dotenv"):
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = load_dotenv
        dotenv.dotenv_values = _dotenv_values
        dotenv.__demostore_lab__ = True
        sys.modules["dotenv"] = dotenv
    _install_systems()
    arrange_data()


# ---------------------------------------------------------------------------
# 11b. DemoStore's systems, offline
#
# In the course they run in Docker (sandbox/systems/compose.yaml). Here they run inside
# the notebook's own process, behind the libraries the course's code imports: oracledb,
# pydantic, fastapi, uvicorn and httpx. An installed library is never shadowed, so on a
# machine with the course's sandbox the same code talks to the real containers.
# ---------------------------------------------------------------------------

#: The sandbox's .env.example: test accounts of DemoStore's systems, no secrets. Set only
#: where nothing else set them, and never the API key.
SANDBOX_SETTINGS = {
    "LEDGERLINE_DSN": "localhost:1521/FREEPDB1",
    "LEDGERLINE_USER": "LL_READER",
    "LEDGERLINE_PASSWORD": "reader",
    "LEDGERLINE_WRITER_USER": "LL_WRITER",
    "LEDGERLINE_WRITER_PASSWORD": "writer",
    "SERVICENOW_URL": "http://127.0.0.1:8020",
    "SERVICENOW_USER": "fde_reader",
    "SERVICENOW_PASSWORD": "reader",
    "SERVICENOW_TASKS_USER": "fde_tasks",
    "SERVICENOW_TASKS_PASSWORD": "tasks",
    "CARRIER_HOST": "127.0.0.1",
    "CARRIER_PORT": "2222",
    "CARRIER_USER": "demostore",
    "CARRIER_PASSWORD": "feed",
    "MAIL_SMTP_HOST": "127.0.0.1",
    "MAIL_SMTP_PORT": "1025",
    "MAILPIT_URL": "http://127.0.0.1:8025",
    "ATLAS_URL": "http://127.0.0.1:8030",
    "OURDB_URL": "postgresql://demostore:demostore@127.0.0.1:5432/assistant",
    "CONFLUENCE_URL": "http://127.0.0.1:8040",
}


_SIM_CLOCK = threading.local()


def _sim_sleep(seconds: float) -> None:
    """A wait inside a stand-in system, scaled like the model's own waits. The seconds also
    run on this thread's simulated clock, which an httpx timeout compares with."""
    if seconds > 0:
        _SIM_CLOCK.t = getattr(_SIM_CLOCK, "t", 0.0) + seconds
        time.sleep(seconds * LabConfig.speed)


# -- Ledgerline, the ERP: oracledb over sqlite3 ------------------------------

_LL_TABLES = {
    # table: [(column, Oracle type, sqlite declaration)]
    "LL_CUST": [("CUST_ID", "NUMBER", "INTEGER PRIMARY KEY"), ("EMAIL_ADDR", "VARCHAR2", "TEXT NOT NULL UNIQUE"),
                ("CUST_NM", "VARCHAR2", "TEXT NOT NULL"), ("MKT_CD", "VARCHAR2", "TEXT NOT NULL"),
                ("CUST_TYP_CD", "CHAR", "TEXT NOT NULL"), ("CRT_DT", "DATE", "LLDATE NOT NULL")],
    "LL_INV_HDR": [("INV_NO", "VARCHAR2", "TEXT PRIMARY KEY"), ("ORD_NO", "VARCHAR2", "TEXT NOT NULL"),
                   ("INV_DT", "DATE", "LLDATE NOT NULL"), ("NET_AMT", "NUMBER", "LLNUM NOT NULL"),
                   ("TAX_AMT", "NUMBER", "LLNUM NOT NULL"), ("CURR_CD", "CHAR", "TEXT NOT NULL")],
    "LL_ORD_HDR": [("ORD_NO", "VARCHAR2", "TEXT PRIMARY KEY"), ("CUST_ID", "NUMBER", "INTEGER NOT NULL"),
                   ("ORD_DT", "DATE", "LLDATE NOT NULL"), ("ORD_STAT_CD", "CHAR", "TEXT NOT NULL"),
                   ("PROM_DT", "DATE", "LLDATE"), ("CURR_CD", "CHAR", "TEXT NOT NULL"),
                   ("ORD_TOT", "NUMBER", "LLNUM NOT NULL")],
    "LL_ORD_LN": [("ORD_NO", "VARCHAR2", "TEXT NOT NULL"), ("LN_NO", "NUMBER", "INTEGER NOT NULL"),
                  ("SKU_CD", "VARCHAR2", "TEXT NOT NULL"), ("ITEM_DESC", "VARCHAR2", "TEXT NOT NULL"),
                  ("QTY", "NUMBER", "INTEGER NOT NULL"), ("UNIT_PRC", "NUMBER", "LLNUM NOT NULL"),
                  ("TAX_AMT", "NUMBER", "LLNUM NOT NULL")],
    "LL_SHPMT": [("SHPMT_ID", "NUMBER", "INTEGER PRIMARY KEY"), ("ORD_NO", "VARCHAR2", "TEXT NOT NULL"),
                 ("LN_NO", "NUMBER", "INTEGER NOT NULL"), ("CARR_CD", "VARCHAR2", "TEXT NOT NULL"),
                 ("TRK_NO", "VARCHAR2", "TEXT NOT NULL"), ("SHIP_DT", "DATE", "LLDATE NOT NULL")],
    "LL_RTN_REQ_STG": [("REQ_ID", "NUMBER", "INTEGER PRIMARY KEY AUTOINCREMENT"),
                       ("ORD_NO", "VARCHAR2", "TEXT NOT NULL"), ("LN_NO", "NUMBER", "INTEGER NOT NULL"),
                       ("RFND_AMT", "NUMBER", "LLNUM NOT NULL"), ("REQ_KEY", "VARCHAR2", "TEXT UNIQUE"),
                       ("STG_STAT_CD", "CHAR", "TEXT DEFAULT 'W' NOT NULL"),
                       ("CRT_TS", "TIMESTAMP(6)", "LLTS DEFAULT CURRENT_TIMESTAMP NOT NULL")],
}
#: What each account of Ledgerline may do, as its owner granted it.
_LL_GRANTS = {
    "LL_READER": ("reader", {"LL_CUST": "S", "LL_ORD_HDR": "S", "LL_ORD_LN": "S", "LL_SHPMT": "S",
                             "LL_INV_HDR": "S"}),
    "LL_WRITER": ("writer", {"LL_RTN_REQ_STG": "SI"}),
}
#: The sandbox's sale day: each write into the staging table waits this many seconds.
LEDGERLINE_SLOW_WRITE = {"seconds": 0.0}
_LL_PATH: Dict[str, str] = {}


def sale_day(on: bool = True, seconds: float = 3.0) -> None:
    """The sandbox's switch for a sale day: every write into Ledgerline's staging table
    waits `seconds` (3, as in the course's recording). sale_day(False) turns it off."""
    LEDGERLINE_SLOW_WRITE["seconds"] = seconds if on else 0.0
    print("[demostore_lab] Ledgerline sale day {}: a staging write takes {} s.".format(
        "ON" if on else "OFF", LEDGERLINE_SLOW_WRITE["seconds"]))


def _ledgerline_file() -> str:
    """Ledgerline's copy for this process: built once from the sandbox's test data."""
    import sqlite3
    import tempfile
    if "path" in _LL_PATH:
        return _LL_PATH["path"]
    sqlite3.register_converter("LLDATE", lambda b: __import__("datetime").datetime.fromisoformat(
        b.decode()))
    sqlite3.register_converter("LLTS", lambda b: __import__("datetime").datetime.fromisoformat(
        b.decode()))
    sqlite3.register_converter("LLNUM", _ll_number)
    from decimal import Decimal
    sqlite3.register_adapter(Decimal, str)
    folder = tempfile.mkdtemp(prefix="demostore_ledgerline_")
    path = os.path.join(folder, "ledgerline.db")
    with sqlite3.connect(path) as db:
        for table, columns in _LL_TABLES.items():
            db.execute("CREATE TABLE {} ({})".format(table, ", ".join(
                "{} {}".format(c, d) for c, _, d in columns)))
        db.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('LL_RTN_REQ_STG', 1000)")
        for line in _LEDGERLINE_DATA.strip().splitlines():
            db.execute(re.sub(r"DATE '(\d{4}-\d\d-\d\d)'", r"'\1 00:00:00'", line.rstrip(";")))
    _LL_PATH["path"] = path
    return path


def _ll_number(raw: bytes) -> Any:
    from decimal import Decimal
    text = raw.decode()
    if _ORACLE_DEFAULTS.fetch_decimals:
        return Decimal(text).normalize() if "e" not in text.lower() else Decimal(text)
    value = float(text)
    return int(value) if value.is_integer() and "." not in text else value


def _ll_computed(value: Any) -> Any:
    """A computed number (net_amt + tax_amt) has no column type; Oracle still sends a NUMBER."""
    from decimal import Decimal
    if isinstance(value, float) and _ORACLE_DEFAULTS.fetch_decimals:
        return Decimal(repr(round(value, 6))).normalize()
    return value


class _OracleDefaults:
    fetch_decimals = False
    arraysize = 100


_ORACLE_DEFAULTS = _OracleDefaults()


class OracleError(Exception):
    """oracledb.Error: the message starts with Oracle's code, like ORA-00942."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.full_code = message.split(":")[0]


class OracleDatabaseError(OracleError):
    pass


class OracleIntegrityError(OracleDatabaseError):
    pass


class OracleInterfaceError(OracleError):
    pass


class _OracleVar:
    def __init__(self, kind: Any) -> None:
        self.type = kind
        self._values: List[Any] = []

    def getvalue(self, pos: int = 0) -> Any:
        return list(self._values)

    def setvalue(self, pos: int, value: Any) -> None:
        self._values = [value]


class _OracleCursor:
    def __init__(self, connection: "_OracleConnection") -> None:
        self.connection = connection
        self._rows: List[tuple] = []
        self._pos = 0
        self.description = None
        self.rowcount = 0
        self.arraysize = _ORACLE_DEFAULTS.arraysize

    def var(self, kind: Any, size: int = 0) -> _OracleVar:
        return _OracleVar(kind)

    def execute(self, statement: str, parameters: Any = None, **kwargs: Any) -> Optional["_OracleCursor"]:
        import sqlite3
        conn = self.connection
        if conn._closed:
            raise OracleInterfaceError("DPY-1001: not connected to database")
        if parameters is not None and not isinstance(parameters, (dict, list, tuple)):
            raise TypeError("parameters must be a dictionary or a sequence")
        binds = dict(parameters) if isinstance(parameters, dict) else {}
        binds.update(kwargs)
        sql = statement.strip()
        if "..." in sql:
            raise OracleDatabaseError("ORA-00936: missing expression - the query still has ... in it. "
                                      "Replace every ... with the name the banner above gives.")
        if sql.endswith(";"):
            raise OracleDatabaseError("ORA-00933: SQL command not properly ended (a statement sent "
                                      "from code has no semicolon at the end)")
        tables = [t.upper() for t in re.findall(r"\bledgerline\.(\w+)", sql, re.I)]
        verb = sql.split(None, 1)[0].upper()
        if verb not in ("SELECT", "WITH") and re.match(r"(?is)select\b", sql):
            verb = "SELECT"
        for table in tables:
            rights = conn._grants.get(table)
            need = "S" if verb in ("SELECT", "WITH") else verb[:1]
            if rights is None:
                raise OracleDatabaseError("ORA-00942: table or view does not exist ({} cannot see "
                                          "LEDGERLINE.{})".format(conn.username, table))
            if need not in rights:
                raise OracleDatabaseError("ORA-01031: insufficient privileges ({} may not {} "
                                          "LEDGERLINE.{})".format(conn.username, verb, table))
        out_var = None
        returning = re.search(r"\s+RETURNING\s+(\w+)\s+INTO\s+:(\w+)\s*$", sql, re.I)
        if returning:
            out_var = binds.pop(returning.group(2), None)
            sql = sql[:returning.start()]
        positional = isinstance(parameters, (list, tuple))
        if positional:
            sql = re.sub(r":(\d+)", "?", sql)
            values: Any = tuple(parameters)
        else:
            names = set(re.findall(r"(?<!:):([A-Za-z_]\w*)", sql))
            missing = sorted(names - set(binds))
            if missing:
                raise OracleDatabaseError("DPY-4010: a bind variable replacement value for "
                                          "placeholder \":{}\" was not provided".format(missing[0]))
            unknown = sorted(set(binds) - names)
            if unknown:
                raise OracleDatabaseError("DPY-4008: no bind placeholder named \":{}\" was found in "
                                          "the SQL text".format(unknown[0]))
            values = binds
        for value in (values.values() if isinstance(values, dict) else values):
            if value is Ellipsis:
                raise OracleDatabaseError("You still have ... in this query's parameters. Replace "
                                          "every ... with the value named beside it.")
        if verb == "INSERT" and "LL_RTN_REQ_STG" in tables and LEDGERLINE_SLOW_WRITE["seconds"]:
            wait = LEDGERLINE_SLOW_WRITE["seconds"]
            limit = (conn.call_timeout or 0) / 1000.0
            if limit and wait > limit:
                _sim_sleep(limit)
                raise OracleDatabaseError("DPY-4024: call timeout of {} ms exceeded".format(
                    conn.call_timeout))
            _sim_sleep(wait)
        if conn.call_timeout and LEDGERLINE_SLOW_READ["seconds"] * 1000 > conn.call_timeout \
                and verb == "SELECT":
            _sim_sleep(conn.call_timeout / 1000.0)
            raise OracleDatabaseError("DPY-4024: call timeout of {} ms exceeded".format(
                conn.call_timeout))
        with _LOCK:
            try:
                cur = conn._db.execute(sql, values)
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper() or "PRIMARY" in str(exc).upper():
                    raise OracleIntegrityError("ORA-00001: unique constraint (LEDGERLINE.SYS_C008841) "
                                               "violated") from None
                raise OracleIntegrityError("ORA-01400: cannot insert NULL ({})".format(exc)) from None
            except sqlite3.OperationalError as exc:
                text = str(exc)
                if "no such table" in text:
                    raise OracleDatabaseError("ORA-00942: table or view does not exist") from None
                if "no such column" in text:
                    raise OracleDatabaseError("ORA-00904: \"{}\": invalid identifier".format(
                        text.split(":")[-1].strip().upper())) from None
                raise OracleDatabaseError("ORA-00900: invalid SQL statement ({})".format(text)) from None
            self.rowcount = cur.rowcount
            if cur.description:
                self.description = [(d[0].upper(), None, None, None, None, None, True)
                                    for d in cur.description]
                self._rows = [tuple(_ll_computed(v) for v in row) for row in cur.fetchall()]
                self._pos = 0
                self.rowcount = 0
                return self
            self.description = None
            self._rows, self._pos = [], 0
            if out_var is not None and returning:
                table = tables[0] if tables else ""
                row = conn._db.execute("SELECT {} FROM ledgerline.{} WHERE rowid = ?".format(
                    returning.group(1), table), (cur.lastrowid,)).fetchone()
                out_var._values = [row[0] if row else None]
        return None

    def fetchone(self) -> Optional[tuple]:
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        self.rowcount += 1
        return row

    def fetchall(self) -> List[tuple]:
        rows = self._rows[self._pos:]
        self._pos = len(self._rows)
        self.rowcount += len(rows)
        return rows

    def fetchmany(self, size: Optional[int] = None) -> List[tuple]:
        size = size or self.arraysize
        rows = self._rows[self._pos:self._pos + size]
        self._pos += len(rows)
        return rows

    def __iter__(self) -> Any:
        while True:
            row = self.fetchone()
            if row is None:
                return
            yield row

    def close(self) -> None:
        self._rows = []

    def __enter__(self) -> "_OracleCursor":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


#: A slow ERP for reads (the middleware's call timeout): 0 = off.
LEDGERLINE_SLOW_READ = {"seconds": 0.0}


class _OracleConnection:
    def __init__(self, user: str, password: str, dsn: str) -> None:
        import sqlite3
        if _has_blank([user, password, dsn]):
            raise OracleInterfaceError("You still have ... in the connection settings: the user, the "
                                       "password and the dsn come from os.environ.")
        account = _LL_GRANTS.get(str(user).upper())
        if account is None or account[0] != password:
            raise OracleDatabaseError("ORA-01017: invalid credential or not authorized; logon denied")
        if not dsn:
            raise OracleDatabaseError("DPY-4001: no credentials specified")
        self.username = str(user).upper()
        self.dsn = dsn
        self._grants = account[1]
        self.call_timeout = 0
        self._closed = False
        self._db = sqlite3.connect(":memory:", detect_types=sqlite3.PARSE_DECLTYPES,
                                   check_same_thread=False, isolation_level=None)
        self._db.execute("ATTACH DATABASE ? AS ledgerline", (_ledgerline_file(),))
        self._db.execute("CREATE TABLE all_tab_columns (owner TEXT, table_name TEXT, column_name "
                         "TEXT, data_type TEXT, column_id INTEGER)")
        for table in self._grants:
            for index, (column, kind, _) in enumerate(_LL_TABLES[table], 1):
                self._db.execute("INSERT INTO all_tab_columns VALUES ('LEDGERLINE', ?, ?, ?, ?)",
                                 (table, column, kind, index))
        self._db.execute("CREATE TABLE dual (dummy TEXT)")
        self._db.execute("INSERT INTO dual VALUES ('X')")

    def cursor(self) -> _OracleCursor:
        return _OracleCursor(self)

    def commit(self) -> None:
        pass   # every statement is written at once in this copy

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self._closed = True

    def ping(self) -> None:
        pass

    def __enter__(self) -> "_OracleConnection":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<oracledb.Connection to {}@{} (demostore_lab copy of Ledgerline)>".format(
            self.username, self.dsn)


def _oracle_connect(user: str = "", password: str = "", dsn: str = "", **_: Any) -> _OracleConnection:
    return _OracleConnection(user, password, dsn)


def _install_oracledb() -> None:
    mod = types.ModuleType("oracledb")
    mod.connect = _oracle_connect
    mod.defaults = _ORACLE_DEFAULTS
    mod.Error = OracleError
    mod.DatabaseError = OracleDatabaseError
    mod.IntegrityError = OracleIntegrityError
    mod.InterfaceError = OracleInterfaceError
    mod.NUMBER, mod.STRING, mod.DATETIME = int, str, "DATETIME"
    mod.Connection, mod.Cursor = _OracleConnection, _OracleCursor
    mod.__demostore_lab__ = True
    sys.modules["oracledb"] = mod


# -- pydantic: BaseModel and ValidationError ---------------------------------


class ValidationError(ValueError):
    """pydantic's ValidationError: what was wrong with which field."""

    def __init__(self, title: str, errors: List[Dict[str, Any]]) -> None:
        self.title = title
        self._errors = errors
        lines = ["{} validation error{} for {}".format(len(errors), "" if len(errors) == 1 else "s",
                                                        title)]
        for e in errors:
            lines.append(".".join(str(x) for x in e["loc"]))
            lines.append("  {} [type={}, input_value={!r}, input_type={}]".format(
                e["msg"], e["type"], e.get("input"), type(e.get("input")).__name__))
        if any(e.get("input") is Ellipsis for e in errors):   # said plainly, for the learner
            lines.append("A blank is still ... - replace every ... with the value named beside it.")
        super().__init__("\n".join(lines))

    def errors(self) -> List[Dict[str, Any]]:
        return list(self._errors)

    def error_count(self) -> int:
        return len(self._errors)


class _FieldInfo:
    def __init__(self, default: Any = Ellipsis, description: Optional[str] = None,
                 **extra: Any) -> None:
        self.default = default
        self.description = description
        self.extra = extra
        self.annotation: Any = None

    def is_required(self) -> bool:
        return self.default is Ellipsis


def _pyd_field(default: Any = Ellipsis, *, description: Optional[str] = None, **extra: Any) -> Any:
    return _FieldInfo(default, description, **extra)


_MISSING = object()


def _coerce(kind: Any, value: Any, loc: Tuple[Any, ...], errors: List[Dict[str, Any]]) -> Any:
    import datetime as _dt
    import typing
    from decimal import Decimal, InvalidOperation
    origin = typing.get_origin(kind)
    args = typing.get_args(kind)

    def fail(msg: str, kind_: str) -> Any:
        errors.append({"type": kind_, "loc": loc, "msg": msg, "input": value})
        return _MISSING

    if kind is Any or kind is None and value is None:
        return value
    if origin is typing.Literal:
        if value in args:
            return value
        return fail("Input should be " + " or ".join(repr(a) for a in args), "literal_error")
    if origin is typing.Union or (sys.version_info >= (3, 10) and isinstance(kind, types.UnionType)):
        if value is None and type(None) in args:
            return None
        trial: List[Dict[str, Any]] = []
        for arg in args:
            if arg is type(None):
                continue
            attempt: List[Dict[str, Any]] = []
            out = _coerce(arg, value, loc, attempt)
            if not attempt:
                return out
            trial.extend(attempt)
        errors.extend(trial[:1] or [{"type": "none_required", "loc": loc, "msg": "Input should be None",
                                     "input": value}])
        return _MISSING
    if kind is type(None):
        return None if value is None else fail("Input should be None", "none_required")
    if origin in (list, typing.List) or kind is list:
        if not isinstance(value, (list, tuple)):
            return fail("Input should be a valid list", "list_type")
        inner = args[0] if args else Any
        return [_coerce(inner, v, loc + (i,), errors) for i, v in enumerate(value)]
    if origin in (dict, typing.Dict) or kind is dict:
        return dict(value) if isinstance(value, dict) else fail("Input should be a valid dictionary",
                                                                "dict_type")
    if isinstance(kind, type) and issubclass(kind, PydanticModel):
        if isinstance(value, kind):
            return value
        if isinstance(value, dict):
            try:
                return kind(**value)
            except ValidationError as exc:
                for e in exc.errors():
                    errors.append(dict(e, loc=loc + tuple(e["loc"])))
                return _MISSING
        return fail("Input should be a valid dictionary or instance of {}".format(kind.__name__),
                    "model_type")
    if kind is bool:
        if isinstance(value, bool):
            return value
        if value in (0, 1, "true", "false", "True", "False", "yes", "no"):
            return value in (1, "true", "True", "yes")
        return fail("Input should be a valid boolean", "bool_type")
    if kind is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
            return int(value)
        return fail("Input should be a valid integer", "int_parsing")
    if kind is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            return fail("Input should be a valid number", "float_parsing")
    if kind is str:
        return value if isinstance(value, str) else fail("Input should be a valid string",
                                                         "string_type")
    if kind is Decimal:
        if isinstance(value, Decimal):
            return value
        if isinstance(value, bool):
            return fail("Decimal input should be an integer, float, string or Decimal object",
                        "decimal_type")
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return fail("Input should be a valid decimal", "decimal_parsing")
    if kind is _dt.datetime:
        if isinstance(value, _dt.datetime):
            return value
        try:
            return _dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return fail("Input should be a valid datetime", "datetime_parsing")
    if kind is _dt.date:
        if isinstance(value, _dt.datetime):
            return value.date() if value.time() == _dt.time() else fail(
                "Datetimes provided to dates should have zero time", "date_from_datetime_inexact")
        if isinstance(value, _dt.date):
            return value
        try:
            return _dt.date.fromisoformat(str(value))
        except ValueError:
            return fail("Input should be a valid date", "date_parsing")
    if isinstance(kind, type):
        return value if isinstance(value, kind) else fail(
            "Input should be an instance of {}".format(kind.__name__), "is_instance_of")
    return value


def _jsonable(value: Any) -> Any:
    import datetime as _dt
    from decimal import Decimal
    if isinstance(value, PydanticModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _schema_of_type(kind: Any, defs: Dict[str, Any]) -> Dict[str, Any]:
    import datetime as _dt
    import typing
    from decimal import Decimal
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin is typing.Literal:
        return {"enum": list(args), "type": "string" if all(isinstance(a, str) for a in args) else "integer"}
    if origin is typing.Union or (sys.version_info >= (3, 10) and isinstance(kind, types.UnionType)):
        return {"anyOf": [_schema_of_type(a, defs) for a in args]}
    if kind is type(None):
        return {"type": "null"}
    if origin in (list, typing.List) or kind is list:
        return {"type": "array", "items": _schema_of_type(args[0], defs) if args else {}}
    if isinstance(kind, type) and issubclass(kind, PydanticModel):
        defs[kind.__name__] = kind._object_schema(defs)
        return {"$ref": "#/$defs/" + kind.__name__}
    simple = {str: {"type": "string"}, int: {"type": "integer"}, float: {"type": "number"},
              bool: {"type": "boolean"}, dict: {"type": "object"},
              Decimal: {"anyOf": [{"type": "number"}, {"type": "string"}]},
              _dt.date: {"format": "date", "type": "string"},
              _dt.datetime: {"format": "date-time", "type": "string"}}
    return dict(simple.get(kind, {}))


class PydanticModel:
    """A stand-in for pydantic.BaseModel: typed fields, checked when the object is made."""

    @classmethod
    def _field_types(cls) -> Dict[str, Any]:
        import typing
        hints = typing.get_type_hints(cls)
        return {n: t for n, t in hints.items()
                if not n.startswith("_") and typing.get_origin(t) is not typing.ClassVar}

    @classmethod
    def _defaults(cls) -> Dict[str, Any]:
        out = {}
        for name in cls._field_types():
            for klass in cls.__mro__:
                if name in vars(klass):
                    value = vars(klass)[name]
                    out[name] = value.default if isinstance(value, _FieldInfo) else value
                    break
        return {k: v for k, v in out.items() if v is not Ellipsis}

    def __init__(self, **data: Any) -> None:
        import copy
        errors: List[Dict[str, Any]] = []
        defaults = self._defaults()
        for name, kind in self._field_types().items():
            if name in data:
                value = _coerce(kind, data[name], (name,), errors)
            elif name in defaults:
                value = copy.deepcopy(defaults[name])
            else:
                errors.append({"type": "missing", "loc": (name,), "msg": "Field required",
                               "input": data})
                continue
            object.__setattr__(self, name, value)
        if errors:
            raise ValidationError(type(self).__name__, errors)

    @classmethod
    def model_validate(cls, obj: Any) -> Any:
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise ValidationError(cls.__name__, [{"type": "model_type", "loc": (), "input": obj,
                                                  "msg": "Input should be a valid dictionary"}])
        return cls(**obj)

    @classmethod
    def model_validate_json(cls, text: Any) -> Any:
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ValidationError(cls.__name__, [{"type": "json_invalid", "loc": (), "input": text,
                                                  "msg": "Invalid JSON: {}".format(exc)}]) from None
        return cls.model_validate(data)

    def model_dump(self, *, mode: str = "python", exclude_none: bool = False, **_: Any) -> Dict[str, Any]:
        out = {}
        for name in self._field_types():
            value = getattr(self, name, None)
            if exclude_none and value is None:
                continue
            if isinstance(value, PydanticModel):
                value = value.model_dump(mode=mode, exclude_none=exclude_none)
            elif isinstance(value, list):
                value = [v.model_dump(mode=mode, exclude_none=exclude_none)
                         if isinstance(v, PydanticModel) else v for v in value]
            out[name] = _jsonable(value) if mode == "json" else value
        return out

    def model_dump_json(self, *, indent: Optional[int] = None, **kwargs: Any) -> str:
        return json.dumps(self.model_dump(mode="json", **kwargs), indent=indent, ensure_ascii=False)

    @classmethod
    def _object_schema(cls, defs: Dict[str, Any]) -> Dict[str, Any]:
        props = {}
        defaults = cls._defaults()
        for name, kind in cls._field_types().items():
            schema = _schema_of_type(kind, defs)
            schema["title"] = name.replace("_", " ").title()
            for klass in cls.__mro__:
                info = vars(klass).get(name)
                if isinstance(info, _FieldInfo) and info.description:
                    schema["description"] = info.description
            if name in defaults:
                schema["default"] = _jsonable(defaults[name])
            props[name] = schema
        required = [n for n in cls._field_types() if n not in defaults]
        out = {"properties": props, "required": required, "title": cls.__name__, "type": "object"}
        return out

    @classmethod
    def model_json_schema(cls) -> Dict[str, Any]:
        defs: Dict[str, Any] = {}
        out = cls._object_schema(defs)
        if defs:
            out["$defs"] = defs
        return out

    @property
    def model_fields_set(self) -> set:
        return set(self._field_types())

    def __eq__(self, other: Any) -> bool:
        return type(other) is type(self) and self.model_dump() == other.model_dump()

    def __repr__(self) -> str:
        return "{}({})".format(type(self).__name__, ", ".join(
            "{}={!r}".format(n, getattr(self, n, None)) for n in self._field_types()))

    __str__ = __repr__


def _install_pydantic() -> None:
    mod = types.ModuleType("pydantic")
    mod.BaseModel = PydanticModel
    mod.ValidationError = ValidationError
    mod.Field = _pyd_field
    mod.__demostore_lab__ = True
    sys.modules["pydantic"] = mod


# -- fastapi, its TestClient, and uvicorn ------------------------------------


class HTTPException(Exception):
    def __init__(self, status_code: int, detail: Any = None,
                 headers: Optional[Dict[str, str]] = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers or {}


class _ParamMarker:
    def __init__(self, where: str, default: Any = Ellipsis, alias: Optional[str] = None) -> None:
        self.where, self.default, self.alias = where, default, alias


def _header(default: Any = Ellipsis, *, alias: Optional[str] = None, **_: Any) -> Any:
    return _ParamMarker("header", default, alias)


def _query(default: Any = Ellipsis, *, alias: Optional[str] = None, **_: Any) -> Any:
    return _ParamMarker("query", default, alias)


def _body(default: Any = Ellipsis, **_: Any) -> Any:
    return _ParamMarker("body", default)


class _Route:
    def __init__(self, method: str, path: str, endpoint: Callable, status_code: int) -> None:
        self.methods = {method}
        self.path = path
        self.endpoint = endpoint
        self.status_code = status_code
        pattern = re.sub(r"\{(\w+)(?::path)?\}", r"(?P<\1>[^/]+)", path)
        self.regex = re.compile("^" + pattern + "$")


class FastAPIApp:
    """A stand-in for fastapi.FastAPI: routes, typed parameters, JSON in and out."""

    def __init__(self, title: str = "FastAPI", **_: Any) -> None:
        self.title = title
        self.routes: List[_Route] = []

    def _add(self, method: str, path: str, status_code: Optional[int]) -> Callable:
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError("A path starts with a slash, like \"/orders/{number}\" - got " + repr(path))

        def deco(fn: Callable) -> Callable:
            self.routes.append(_Route(method, path, fn, status_code or 200))
            return fn
        return deco

    def get(self, path: str, *, status_code: Optional[int] = None, **_: Any) -> Callable:
        return self._add("GET", path, status_code)

    def post(self, path: str, *, status_code: Optional[int] = None, **_: Any) -> Callable:
        return self._add("POST", path, status_code)

    def put(self, path: str, *, status_code: Optional[int] = None, **_: Any) -> Callable:
        return self._add("PUT", path, status_code)

    def delete(self, path: str, *, status_code: Optional[int] = None, **_: Any) -> Callable:
        return self._add("DELETE", path, status_code)

    def mount(self, path: str, app: Any = None, name: Any = None) -> None:
        pass

    def add_middleware(self, *_: Any, **__: Any) -> None:
        pass

    def openapi(self) -> Dict[str, Any]:
        """A small version of the docs FastAPI writes: every endpoint and its parameters."""
        import inspect
        import typing
        paths: Dict[str, Any] = {}
        for route in self.routes:
            if route.path.startswith(("/docs", "/openapi")):
                continue
            params = []
            hints = typing.get_type_hints(route.endpoint)
            for name, param in inspect.signature(route.endpoint).parameters.items():
                marker = param.default if isinstance(param.default, _ParamMarker) else None
                kind = hints.get(name)
                if "{" + name + "}" in route.path:
                    where = "path"
                elif marker is not None:
                    where = marker.where
                elif isinstance(kind, type) and issubclass(kind, PydanticModel):
                    where = "body"
                else:
                    where = "query"
                label = (marker.alias if marker and marker.alias else
                         name.replace("_", "-") if where == "header" else name)
                params.append({"name": label, "in": where})
            answer = hints.get("return")
            entry = {"summary": (route.endpoint.__doc__ or route.endpoint.__name__).strip().split("\n")[0],
                     "parameters": [p for p in params if p["in"] != "body"]}
            if any(p["in"] == "body" for p in params):
                entry["requestBody"] = True
            if isinstance(answer, type) and issubclass(answer, PydanticModel):
                entry["response"] = answer.model_json_schema()
            paths.setdefault(route.path, {})[next(iter(route.methods)).lower()] = entry
        return {"openapi": "3.1.0", "info": {"title": self.title}, "paths": paths}

    def handle(self, method: str, path: str, query: Dict[str, str], headers: Dict[str, str],
               body: Any) -> Tuple[int, Dict[str, str], Any]:
        """One request: (status, headers, JSON payload or text)."""
        import inspect
        import typing
        if method == "GET" and path == "/openapi.json":
            return 200, {"content-type": "application/json"}, self.openapi()
        if method == "GET" and path == "/docs":
            spec = self.openapi()
            lines = ["<!doctype html><title>{} - docs</title><h1>{}</h1>".format(self.title, self.title)]
            for p, ops in spec["paths"].items():
                for verb, op in ops.items():
                    lines.append("<p><b>{} {}</b> - {} ({})</p>".format(
                        verb.upper(), p, op["summary"], ", ".join(
                            "{} in {}".format(x["name"], x["in"]) for x in op["parameters"])))
            return 200, {"content-type": "text/html"}, "\n".join(lines)
        lowered = {k.lower(): v for k, v in headers.items()}
        allowed = False
        for route in self.routes:
            match = route.regex.match(path)
            if not match:
                continue
            allowed = True
            if method not in route.methods:
                continue
            hints = typing.get_type_hints(route.endpoint)
            kwargs: Dict[str, Any] = {}
            errors: List[Dict[str, Any]] = []
            for name, param in inspect.signature(route.endpoint).parameters.items():
                kind = hints.get(name, str)
                marker = param.default if isinstance(param.default, _ParamMarker) else None
                default = marker.default if marker else param.default
                if name in match.groupdict():
                    raw, where = match.group(name), "path"
                elif marker is not None and marker.where == "header":
                    label = (marker.alias or name.replace("_", "-")).lower()
                    raw, where = lowered.get(label, _MISSING), "header"
                    name_in_error = label
                elif isinstance(kind, type) and issubclass(kind, PydanticModel) or kind is dict:
                    raw, where = (body if body is not None else _MISSING), "body"
                else:
                    raw, where = query.get(name, _MISSING), "query"
                if raw is _MISSING:
                    if default is not inspect.Parameter.empty and default is not Ellipsis:
                        kwargs[name] = default
                        continue
                    errors.append({"type": "missing", "loc": [where, name_in_error if where == "header"
                                                              else name], "msg": "Field required",
                                   "input": None})
                    continue
                if where == "body" and isinstance(kind, type) and issubclass(kind, PydanticModel):
                    try:
                        kwargs[name] = kind.model_validate(raw)
                    except ValidationError as exc:
                        errors.extend(dict(e, loc=["body"] + list(e["loc"])) for e in exc.errors())
                    continue
                problems: List[Dict[str, Any]] = []
                value = _coerce(kind, raw, (where, name), problems)
                if problems:
                    errors.extend(dict(e, loc=list(e["loc"])) for e in problems)
                else:
                    kwargs[name] = value
            if errors:
                return 422, {"content-type": "application/json"}, {"detail": [
                    {k: v for k, v in e.items()} for e in errors]}
            try:
                result = route.endpoint(**kwargs)
            except HTTPException as exc:
                return exc.status_code, dict(exc.headers, **{"content-type": "application/json"}), \
                    {"detail": exc.detail}
            return route.status_code, {"content-type": "application/json"}, _jsonable(result)
        if allowed:
            return 405, {"content-type": "application/json"}, {"detail": "Method Not Allowed"}
        return 404, {"content-type": "application/json"}, {"detail": "Not Found"}


class _Headers(dict):
    """Header names in any case, as in HTTP."""

    def __init__(self, data: Optional[Dict[str, str]] = None) -> None:
        super().__init__({str(k).lower(): str(v) for k, v in (data or {}).items()})

    def __getitem__(self, key: str) -> str:
        if key is Ellipsis:
            raise KeyError("A header name is still ... - write the name named beside it.")
        return super().__getitem__(key.lower())

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key.lower(), default)

    def __contains__(self, key: object) -> bool:
        return super().__contains__(str(key).lower())


_REASONS = {200: "OK", 201: "Created", 204: "No Content", 400: "Bad Request", 401: "Unauthorized",
            403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
            422: "Unprocessable Entity", 429: "Too Many Requests", 500: "Internal Server Error",
            502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout"}


class HTTPXHTTPError(Exception):
    pass


class HTTPXStatusError(HTTPXHTTPError):
    def __init__(self, message: str, *, request: Any = None, response: Any = None) -> None:
        super().__init__(message)
        self.request = request
        self.response = response


class HTTPXTimeoutException(HTTPXHTTPError):
    pass


class HTTPXReadTimeout(HTTPXTimeoutException):
    pass


class HTTPXConnectError(HTTPXHTTPError):
    pass


class HTTPXResponse:
    """httpx.Response: the status, the headers, the body."""

    def __init__(self, status_code: int, headers: Dict[str, str], payload: Any, url: str,
                 method: str = "GET") -> None:
        self.status_code = status_code
        self.headers = _Headers(headers)
        self.url = url
        self.request = types.SimpleNamespace(url=url, method=method)
        self.reason_phrase = _REASONS.get(status_code, "")
        if isinstance(payload, (bytes, bytearray)):
            self.content = bytes(payload)
        elif isinstance(payload, str):
            self.content = payload.encode()
        else:
            self.content = json.dumps(payload).encode()
        self.text = self.content.decode("utf-8", "replace")
        self.is_success = 200 <= status_code < 300
        self.is_error = status_code >= 400

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> "HTTPXResponse":
        if self.status_code < 400:
            return self
        kind = "Client error" if self.status_code < 500 else "Server error"
        raise HTTPXStatusError(
            "{} '{} {}' for url '{}'\nFor more information check: https://developer.mozilla.org/"
            "en-US/docs/Web/HTTP/Status/{}".format(kind, self.status_code, self.reason_phrase,
                                                   self.url, self.status_code),
            request=self.request, response=self)

    def __repr__(self) -> str:
        return "<Response [{} {}]>".format(self.status_code, self.reason_phrase)


class TestClient:
    """fastapi.testclient.TestClient: requests to the app, with no server running."""

    __test__ = False   # not a pytest test class

    def __init__(self, app: Any, raise_server_exceptions: bool = True, **_: Any) -> None:
        self.app = app
        self.raise_server_exceptions = raise_server_exceptions

    def request(self, method: str, url: str, *, params: Any = None, headers: Any = None,
                json: Any = None, **_: Any) -> HTTPXResponse:
        from urllib.parse import parse_qsl, urlsplit
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query))
        query.update({k: str(v) for k, v in (params or {}).items()})
        try:
            status, out_headers, payload = self.app.handle(method.upper(), parts.path or "/", query,
                                                           dict(headers or {}), json)
        except Exception:  # noqa: BLE001 - the app's own error, as a server would see it
            if self.raise_server_exceptions:
                raise
            status, out_headers, payload = 500, {"content-type": "text/plain"}, "Internal Server Error"
        return HTTPXResponse(status, out_headers, payload, "http://testserver" + url, method.upper())

    def get(self, url: str, **kwargs: Any) -> HTTPXResponse:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> HTTPXResponse:
        return self.request("POST", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> HTTPXResponse:
        return self.request("PUT", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> HTTPXResponse:
        return self.request("DELETE", url, **kwargs)

    def __enter__(self) -> "TestClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


#: Services listening in this process, by port: the stand-ins and every app started with
#: uvicorn.run().
_SERVICES: Dict[int, Callable] = {}


def _uvicorn_run(app: Any, host: str = "127.0.0.1", port: int = 8000, **_: Any) -> None:
    """uvicorn.run: here the app starts listening inside this notebook, and the call returns
    at once, so the next cell can send it requests."""
    if hasattr(app, "handle"):
        _SERVICES[int(port)] = lambda method, path, query, headers, body, auth: app.handle(
            method, path, query, headers, body)
    print("INFO:     Uvicorn running on http://{}:{} (inside this notebook - the lab's stand-in; "
          "requests to it are answered here)".format(host, port))


def _install_web() -> None:
    fastapi = types.ModuleType("fastapi")
    fastapi.FastAPI = FastAPIApp
    fastapi.HTTPException = HTTPException
    fastapi.Header = _header
    fastapi.Query = _query
    fastapi.Body = _body
    fastapi.__demostore_lab__ = True
    fastapi.__path__ = []
    testclient = types.ModuleType("fastapi.testclient")
    testclient.TestClient = TestClient
    testclient.__demostore_lab__ = True
    fastapi.testclient = testclient
    sys.modules["fastapi"] = fastapi
    sys.modules["fastapi.testclient"] = testclient
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = _uvicorn_run
    uvicorn.__demostore_lab__ = True
    sys.modules["uvicorn"] = uvicorn


# -- httpx: requests to DemoStore's systems ----------------------------------


def _port_of(url: str) -> Tuple[Optional[int], str, Dict[str, str]]:
    from urllib.parse import parse_qsl, urlsplit
    parts = urlsplit(url)
    if parts.hostname not in ("127.0.0.1", "localhost", "0.0.0.0", "testserver"):
        return None, parts.path, {}
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return port, parts.path or "/", dict(parse_qsl(parts.query))


def _httpx_request(method: str, url: str, *, params: Any = None, json: Any = None,
                   data: Any = None, headers: Any = None, auth: Any = None,
                   timeout: Any = 5.0, **_: Any) -> HTTPXResponse:
    from urllib.parse import urlencode
    _reject_blanks(url=url, params=params, json=json, headers=headers, auth=auth, timeout=timeout)
    port, path, query = _port_of(str(url))
    query.update({str(k): str(v) for k, v in (params or {}).items()})
    full = str(url).split("?")[0] + ("?" + urlencode(query) if query else "")
    service = _SERVICES.get(port) if port else None
    if service is None:
        raise HTTPXConnectError("[Errno 111] Connection refused: nothing listens on {} in this lab"
                                .format(str(url).split("?")[0]))
    start = getattr(_SIM_CLOCK, "t", 0.0)
    status, out_headers, payload = service(method, path, query, dict(headers or {}),
                                           json if json is not None else data, auth)
    elapsed = getattr(_SIM_CLOCK, "t", 0.0) - start   # the seconds the systems took
    limit = getattr(timeout, "read", timeout)
    if isinstance(limit, (int, float)) and elapsed > limit:
        raise HTTPXReadTimeout("timed out")
    return HTTPXResponse(status, out_headers, payload, full, method)


def _install_httpx() -> None:
    mod = types.ModuleType("httpx")
    mod.request = _httpx_request
    for verb in ("get", "post", "put", "delete", "patch"):
        setattr(mod, verb, (lambda v: lambda url, **kw: _httpx_request(v.upper(), url, **kw))(verb))
    mod.Response = HTTPXResponse
    mod.HTTPError = HTTPXHTTPError
    mod.HTTPStatusError = HTTPXStatusError
    mod.TimeoutException = HTTPXTimeoutException
    mod.ReadTimeout = HTTPXReadTimeout
    mod.ConnectError = HTTPXConnectError
    mod.__demostore_lab__ = True
    sys.modules["httpx"] = mod


# -- ServiceNow: the Table API (sandbox/systems/servicenow/sim.py, the same data) --

_SN_COUNT = 2040
_SN_LIMIT_MAX = 100
_SN_PER_SECOND = 5
_SN_MARKETS = ["UK", "US", "DE", "FR", "IT"]
_SN_NAMES = ["Maya Ross", "Tom Baker", "Lea Schmidt", "Paul Martin", "Giulia Conti", "Sam Lee", "Ines Dubois",
             "Ben Taylor", "Lena Fischer", "Marco Bianchi", "Luca Ferri", "Anna Weber", "Chloe Martin",
             "Oliver Smith", "Sofia Ricci"]
_SN_ITEMS = ["Aero 14 laptop", "Aero 14 Pro laptop", "Nova 24 monitor", "Nova 27 monitor", "Volt 8 graphics card",
             "Wi-Fi router R6", "SSD 1 TB", "Keyboard K2", "Mouse M3", "Power supply 850 W", "Headset H5",
             "Webcam C2"]
_SN_QUESTIONS = [
    ("order_status", 38, ["Hi, where is my order {order}? It was due on {day}.", "When will order {order} arrive?",
                          "Order {order} still says processing. When will it ship?",
                          "Tracking for {order} has not moved for three days."]),
    ("return_request", 20, ["I want to return the {item} from order {order}. It is too loud.",
                            "The {item} from {order} arrived broken. How do I send it back?",
                            "Can I still return the {item}? I bought it {days} days ago."]),
    ("policy_question", 15, ["How many days do I have to return something I bought online?",
                             "Is the warranty on a {item} one year or two?",
                             "Do you deliver to {market} on Saturdays?"]),
    ("product_question", 13, ["Is the {item} in stock?", "Does the {item} work with a Mac?",
                              "What is the difference between the Aero 14 and the Aero 14 Pro?"]),
    ("contract_price", 5, ["We have a company account. What is our price for {qty} {item}s?",
                           "I buy for my small office. Do you give a discount if I order {qty} monitors?"]),
    ("other", 9, ["Third time I am writing. I want a real person, now!", "Do you buy back old laptops?",
                  "Please change the email on my account to {email}."]),
]
_SN_HOME = {"Maya Ross": "UK", "Tom Baker": "UK", "Lea Schmidt": "US", "Paul Martin": "DE", "Sam Lee": "UK",
            "Ines Dubois": "DE", "Ben Taylor": "FR", "Lena Fischer": "US", "Marco Bianchi": "US",
            "Luca Ferri": "US"}
_SN_PHONES = {"UK": "020 7946 0{n:03d}", "US": "+1 202 555 0{n:03d}", "DE": "030 23125 {n:03d}",
              "FR": "01 99 00 {n:03d}", "IT": "+39 02 0000 0{n:03d}"}
_SN_REPLIES = {
    "order_status": "Thanks, I checked: the parcel is with the carrier and should arrive within two days.",
    "return_request": "I have opened a return for you. You will get a label by email.",
    "policy_question": "Our policy page has the details, and I have sent you the link.",
    "product_question": "Let me check that with the team and come back to you today.",
    "contract_price": "I have passed this to our business sales team, they will send you an offer.",
    "other": "I understand. A colleague will take over this chat.",
}
_SN_STATE: Dict[str, Any] = {"chats": None, "calls": [], "tasks": [], "live": {}}


def _sn_chats() -> List[Dict[str, Any]]:
    import datetime as _dt
    if _SN_STATE["chats"] is not None:
        return _SN_STATE["chats"]
    rnd = random.Random(2026)
    more = random.Random(1604)
    shares = [q[1] for q in _SN_QUESTIONS]
    start = _dt.datetime(2026, 4, 1, 8, 0, 0)
    chats = []
    for i in range(_SN_COUNT):
        intent, _, templates = rnd.choices(_SN_QUESTIONS, weights=shares)[0]
        name = rnd.choice(_SN_NAMES)
        email = name.lower().replace(" ", ".") + "@example.com"
        market = rnd.choice(_SN_MARKETS)
        market = _SN_HOME.get(name, market)
        message = rnd.choice(templates).format(
            order="DS-{}".format(18000 + rnd.randrange(2400)), item=rnd.choice(_SN_ITEMS),
            day=rnd.choice(["Monday", "Tuesday", "Friday"]), days=rnd.randrange(5, 40), market=market,
            qty=rnd.choice([5, 10, 20]), email=email)
        if rnd.random() < 0.02:
            message += " My card is 4111 1111 1111 1111 if you need it."
        if i > 0 and more.random() < 0.03:
            message += " You can call me on " + _SN_PHONES[market].format(n=more.randrange(1000)) + "."
        if i > 0 and name in _SN_HOME and more.random() < 0.05:
            market_field = ""
        else:
            market_field = market
        opened = start + _dt.timedelta(minutes=127 * i + rnd.randrange(60))
        chats.append({
            "sys_id": hashlib.md5("chat-{}".format(i).encode()).hexdigest(),
            "number": "IMS{:07d}".format(1001 + i),
            "opened_at": opened.strftime("%Y-%m-%d %H:%M:%S"),
            "channel": "chat",
            "state": "closed_complete",
            "u_market": market_field,
            "opened_for": email,
            "short_description": message[:80],
            "transcript": "{}: {}\nAgent: {}".format(name, message, _SN_REPLIES[intent]),
        })
    _SN_STATE["chats"] = chats
    return chats


def _basic(auth: Any) -> Tuple[str, str]:
    if isinstance(auth, (tuple, list)) and len(auth) == 2:
        return str(auth[0]), str(auth[1])
    return "", ""


def _servicenow(method: str, path: str, query: Dict[str, str], headers: Dict[str, str], body: Any,
                auth: Any) -> Tuple[int, Dict[str, str], Any]:
    import datetime as _dt
    user = _basic(auth)
    unauthorized = (401, {"WWW-Authenticate": "Basic"}, {"error": {"message": "User Not Authenticated"},
                                                          "status": "failure"})
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if path == "/api/now/table/interaction" and method == "GET":
        if user != ("fde_reader", "reader"):
            return unauthorized
        now = time.monotonic()
        with _LOCK:
            calls = _SN_STATE["calls"]
            calls[:] = [t for t in calls if now - t < 1.0] + [now]
            busy = len(calls) > _SN_PER_SECOND
        if busy:
            return 429, {"Retry-After": "1"}, {"error": {"message": "Too Many Requests: rate limit exceeded"},
                                               "status": "failure"}
        try:
            limit = max(1, min(int(query.get("sysparm_limit", 100)), _SN_LIMIT_MAX))
            offset = int(query.get("sysparm_offset", 0))
        except ValueError:
            return 400, {}, {"error": {"message": "sysparm_limit and sysparm_offset are numbers"}}
        rows = list(_sn_chats())
        for part in query.get("sysparm_query", "").split("^"):
            if part.startswith("ORDERBY"):
                rows = sorted(rows, key=lambda c: c.get(part[7:], ""))
            elif ">" in part:
                field, value = part.split(">", 1)
                rows = [c for c in rows if c.get(field, "") > value]
            elif "=" in part:
                field, value = part.split("=", 1)
                rows = [c for c in rows if c.get(field, "") == value]
        return 200, {"X-Total-Count": str(len(rows))}, {"result": rows[offset:offset + limit]}
    if path == "/api/now/table/interaction" and method == "POST":
        if user != ("fde_tasks", "tasks"):
            return unauthorized
        body = body or {}
        conversation = str(body.get("u_conversation", ""))
        live = _SN_STATE["live"]
        if conversation not in live:
            live[conversation] = {"number": "IMS{:07d}".format(1001 + len(live)), "state": "waiting for an agent",
                                  "opened_at": stamp, "u_conversation": conversation, "messages": []}
        live[conversation]["messages"].append(str(body.get("short_description", ""))[:160])
        return 201, {}, {"result": live[conversation]}
    if path == "/api/now/table/sc_task":
        if user != ("fde_tasks", "tasks"):
            return unauthorized
        tasks = _SN_STATE["tasks"]
        if method == "POST":
            body = body or {}
            number = "TASK{:07d}".format(10001 + len(tasks))
            task = {"sys_id": hashlib.md5(number.encode()).hexdigest(), "number": number,
                    "short_description": str(body.get("short_description", ""))[:160],
                    "u_draft": body.get("u_draft"), "approval": "requested", "sys_created_on": stamp,
                    "sys_updated_on": stamp}
            tasks.append(task)
            return 201, {}, {"result": task}
        q = query.get("sysparm_query", "")
        rows = tasks
        if q.startswith("approval!="):
            rows = [t for t in tasks if t["approval"] != q[10:]]
        elif q.startswith("approval="):
            rows = [t for t in tasks if t["approval"] == q[9:]]
        elif q.startswith("u_draft="):
            rows = [t for t in tasks if str(t["u_draft"]) == q[8:]]
        return 200, {}, {"result": rows}
    return 404, {}, {"error": {"message": "No such table or path: " + path}}


def servicenow_decide(task_number: str, decision: str = "approve") -> Dict[str, Any]:
    """Play the support team member on ServiceNow's approvals page: approve or reject one task."""
    import datetime as _dt
    for task in _SN_STATE["tasks"]:
        if task["number"] == task_number and task["approval"] == "requested":
            task["approval"] = {"approve": "approved", "reject": "rejected"}[decision]
            task["sys_updated_on"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print("[ServiceNow page] {} {} by a support team member".format(task_number, task["approval"]))
            return task
    raise LookupError("no open task {}".format(task_number))


def servicenow_queue() -> List[Dict[str, Any]]:
    """ServiceNow's live chat queue, as the support team sees it on its page."""
    return list(_SN_STATE["live"].values())


# -- The carrier's SFTP server: paramiko -------------------------------------

#: The carrier's nightly files, as its server holds them (sandbox/systems/carrier/upload):
#: 20 and 21 October keep the agreement; on 22 October the carrier's new export adds a
#: column, pickup_point, in the middle and writes Latin-1.
CARRIER_NIGHTS = {
    'carrier-2026-10-20.csv': b'tracking,status,place,date\r\nEP-7718204,in transit,Leeds depot,2026-10-20\r\nEP-7718001,delivered,front door,2026-10-14\r\nEP-7718311,in transit,Newark hub,2026-10-20\r\nEP-7718004,delivered,front door,2026-10-14\r\nEP-7718122,delivered,front door,2026-10-20\r\nEP-7718390,in transit,Chicago hub,2026-10-20\r\nEP-7718455,in transit,Milan depot,2026-10-20\r\nEP-7718240,delivered,front door,2026-10-20\r\nEP-7718241,in transit,Atlanta hub,2026-10-20\r\nEP-7718377,out for delivery,Bristol depot,2026-10-22\r\nEP-7718150,out for delivery,Munich depot,2026-10-22\r\nEP-7718420,in transit,Lyon hub,2026-10-20\r\nEP-7718133,in transit,Bologna hub,2026-10-15\r\nEP-7718470,delivered,reception,2026-10-20\r\nEP-7718402,in transit,Cologne hub,2026-10-20\r\nEP-7718403,in transit,Cologne hub,2026-10-20\r\nEP-7718016,delivered,front door,2026-10-14\r\nEP-7718017,delivered,front door,2026-10-14\r\nEP-7718018,delivered,front door,2026-10-14\r\nEP-7718019,delivered,front door,2026-10-14\r\nEP-7718020,delivered,front door,2026-10-14\r\nEP-7718021,delivered,front door,2026-10-14\r\nEP-7718022,delivered,front door,2026-10-14\r\nEP-7718023,delivered,front door,2026-10-14\r\nEP-7718024,delivered,front door,2026-10-14\r\nEP-7718025,delivered,front door,2026-10-14\r\nEP-7718026,delivered,front door,2026-10-14\r\nEP-7718027,delivered,front door,2026-10-14\r\nEP-7718028,delivered,front door,2026-10-14\r\nEP-7718029,delivered,front door,2026-10-14\r\nEP-7718030,delivered,front door,2026-10-14\r\nEP-7718031,delivered,front door,2026-10-14\r\nEP-7718032,delivered,front door,2026-10-14\r\n',
    'carrier-2026-10-21.csv': b'tracking,status,place,date\r\nEP-7718204,in transit,Leeds depot,2026-10-21\r\nEP-7718001,delivered,front door,2026-10-14\r\nEP-7718311,in transit,Newark hub,2026-10-21\r\nEP-7718004,delivered,front door,2026-10-14\r\nEP-7718122,delivered,front door,2026-10-21\r\nEP-7718390,in transit,Chicago hub,2026-10-21\r\nEP-7718455,in transit,Milan depot,2026-10-21\r\nEP-7718240,delivered,front door,2026-10-20\r\nEP-7718241,in transit,Atlanta hub,2026-10-21\r\nEP-7718377,out for delivery,Bristol depot,2026-10-22\r\nEP-7718150,out for delivery,Munich depot,2026-10-22\r\nEP-7718420,in transit,Lyon hub,2026-10-21\r\nEP-7718133,in transit,Bologna hub,2026-10-15\r\nEP-7718470,delivered,reception,2026-10-20\r\nEP-7718402,in transit,Cologne hub,2026-10-21\r\nEP-7718403,in transit,Cologne hub,2026-10-21\r\nEP-7718016,delivered,front door,2026-10-14\r\nEP-7718017,delivered,front door,2026-10-14\r\nEP-7718018,delivered,front door,2026-10-14\r\nEP-7718019,delivered,front door,2026-10-14\r\nEP-7718020,delivered,front door,2026-10-14\r\nEP-7718021,delivered,front door,2026-10-14\r\nEP-7718022,delivered,front door,2026-10-14\r\nEP-7718023,delivered,front door,2026-10-14\r\nEP-7718024,delivered,front door,2026-10-14\r\nEP-7718025,delivered,front door,2026-10-14\r\nEP-7718026,delivered,front door,2026-10-14\r\nEP-7718027,delivered,front door,2026-10-14\r\nEP-7718028,delivered,front door,2026-10-14\r\nEP-7718029,delivered,front door,2026-10-14\r\nEP-7718030,delivered,front door,2026-10-14\r\nEP-7718031,delivered,front door,2026-10-14\r\nEP-7718032,delivered,front door,2026-10-14\r\n',
    'carrier-2026-10-22.csv': b'tracking,status,pickup_point,place,date\r\nEP-7718204,out for delivery,"Locker 4, Leeds Station",Leeds depot,2026-10-22\r\nEP-7718001,delivered,,front door,2026-10-14\r\nEP-7718311,out for delivery,,Newark hub,2026-10-22\r\nEP-7718004,delivered,,front door,2026-10-14\r\nEP-7718122,delivered,,front door,2026-10-22\r\nEP-7718390,in transit,,Chicago hub,2026-10-22\r\nEP-7718455,in transit,,Milan depot,2026-10-22\r\nEP-7718240,delivered,,front door,2026-10-20\r\nEP-7718241,delivered,,front door,2026-10-22\r\nEP-7718377,out for delivery,,Bristol depot,2026-10-22\r\nEP-7718150,out for delivery,,Munich depot,2026-10-22\r\nEP-7718420,in transit,,Lyon hub,2026-10-22\r\nEP-7718133,in transit,,Bologna hub,2026-10-15\r\nEP-7718470,delivered,,reception,2026-10-20\r\nEP-7718402,delivered,"Packstation 112, K\xf6ln",front door,2026-10-22\r\nEP-7718403,delivered,"Packstation 112, K\xf6ln",front door,2026-10-22\r\nEP-7718016,delivered,,front door,2026-10-14\r\nEP-7718017,delivered,,front door,2026-10-14\r\nEP-7718018,delivered,,front door,2026-10-14\r\nEP-7718019,delivered,,front door,2026-10-14\r\nEP-7718020,delivered,,front door,2026-10-14\r\nEP-7718021,delivered,,front door,2026-10-14\r\nEP-7718022,delivered,,front door,2026-10-14\r\nEP-7718023,delivered,,front door,2026-10-14\r\nEP-7718024,delivered,,front door,2026-10-14\r\nEP-7718025,delivered,,front door,2026-10-14\r\nEP-7718026,delivered,,front door,2026-10-14\r\nEP-7718027,delivered,,front door,2026-10-14\r\nEP-7718028,delivered,,front door,2026-10-14\r\nEP-7718029,delivered,,front door,2026-10-14\r\nEP-7718030,delivered,,front door,2026-10-14\r\nEP-7718031,delivered,,front door,2026-10-14\r\nEP-7718032,delivered,,front door,2026-10-14\r\n',
}
_CARRIER_ACCOUNT = ("demostore", "feed")


class SSHException(Exception):
    pass


class AuthenticationException(SSHException):
    pass


class _Transport:
    """paramiko.Transport: a connection to the carrier's SFTP server."""

    def __init__(self, sock: Any) -> None:
        if _has_blank(sock):
            raise ValueError("You still have ... in the address. It is (host, port).")
        host, port = sock if isinstance(sock, tuple) else (sock, 22)
        if (str(host), int(port)) not in (("127.0.0.1", 2222), ("localhost", 2222)):
            raise SSHException("Unable to connect to {}:{}: nothing listens there in this lab".format(host, port))
        self.user: Optional[str] = None
        self.active = True

    def connect(self, username: Optional[str] = None, password: Optional[str] = None, **_: Any) -> None:
        if _has_blank([username, password]):
            raise ValueError("You still have ... in the login. The user and the password come from "
                             "the settings: os.environ[\"CARRIER_USER\"], os.environ[\"CARRIER_PASSWORD\"].")
        if (username, password) != _CARRIER_ACCOUNT:
            raise AuthenticationException("Authentication failed.")
        self.user = username

    def close(self) -> None:
        self.active = False


class _SFTPClient:
    """paramiko.SFTPClient: list the carrier's folder, copy a file to our side. Read only."""

    def __init__(self, transport: _Transport) -> None:
        if transport.user is None:
            raise SSHException("No existing session")
        self.transport = transport

    @classmethod
    def from_transport(cls, transport: _Transport) -> "_SFTPClient":
        return cls(transport)

    def _check(self) -> None:
        if not self.transport.active:
            raise SSHException("Socket is closed")

    def listdir(self, path: str = ".") -> List[str]:
        self._check()
        if path.strip("/") != "upload":
            raise FileNotFoundError(2, "No such file", path)
        return list(reversed(sorted(CARRIER_NIGHTS)))   # a server lists in its own order

    def get(self, remotepath: str, localpath: str) -> None:
        self._check()
        name = remotepath.split("/")[-1]
        if remotepath.strip("/").split("/")[0] != "upload" or name not in CARRIER_NIGHTS:
            raise FileNotFoundError(2, "No such file", remotepath)
        with open(localpath, "wb") as handle:
            handle.write(CARRIER_NIGHTS[name])

    def put(self, *_: Any, **__: Any) -> None:
        raise PermissionError(13, "Permission denied: the carrier's account is read only")

    def close(self) -> None:
        pass


def _install_paramiko() -> None:
    mod = types.ModuleType("paramiko")
    mod.Transport = _Transport
    mod.SFTPClient = _SFTPClient
    mod.SSHException = SSHException
    mod.AuthenticationException = AuthenticationException
    mod.__demostore_lab__ = True
    sys.modules["paramiko"] = mod


def catch_up_chats(path: str = "data/chats.json") -> int:
    """The file the pull of old chats wrote: every ServiceNow chat under its sys_id."""
    if os.path.exists(path):
        return 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    chats = {c["sys_id"]: c for c in sorted(_sn_chats(), key=lambda c: c["opened_at"])}
    with open(path, "w") as handle:
        json.dump(chats, handle)
    print("[demostore_lab] {} written: the {} chats the pull from ServiceNow saved".format(path, len(chats)))
    return len(chats)


# -- Mailpit: the test mail server (SMTP in, an API to read what was sent) ---

_MAILBOX: List[Dict[str, Any]] = []


class _LabSMTP:
    """smtplib.SMTP for the sandbox's Mailpit address; any other address is the real SMTP."""

    def __new__(cls, host: str = "", port: int = 0, *args: Any, **kwargs: Any) -> Any:
        if (str(host), int(port or 0)) in (("127.0.0.1", 1025), ("localhost", 1025)):
            return object.__new__(cls)
        return _REAL_SMTP(host, port, *args, **kwargs)

    def __init__(self, host: str = "", port: int = 0, *_: Any, **__: Any) -> None:
        self.host, self.port = host, port

    def send_message(self, msg: Any, from_addr: Optional[str] = None, to_addrs: Any = None, **_: Any) -> dict:
        import datetime as _dt
        body = msg.get_content() if hasattr(msg, "get_content") else str(msg)
        _MAILBOX.append({"ID": "mail{:04d}".format(len(_MAILBOX) + 1), "From": {"Address": str(msg["From"])},
                         "To": [{"Address": str(msg["To"])}], "Subject": str(msg["Subject"]),
                         "Snippet": " ".join(str(body).split())[:200], "Text": str(body),
                         "Created": _dt.datetime.now(_dt.timezone.utc).isoformat()})
        return {}

    def sendmail(self, from_addr: str, to_addrs: Any, msg: Any, **_: Any) -> dict:
        from email import message_from_string
        parsed = message_from_string(msg if isinstance(msg, str) else msg.decode())
        return self.send_message(parsed)

    def login(self, *_: Any) -> None:
        pass

    def starttls(self, *_: Any, **__: Any) -> None:
        pass

    def quit(self) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self) -> "_LabSMTP":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


_REAL_SMTP: Any = None


def _mailpit(method: str, path: str, query: Dict[str, str], headers: Dict[str, str], body: Any,
             auth: Any) -> Tuple[int, Dict[str, str], Any]:
    mails = list(reversed(_MAILBOX))   # the newest first, as Mailpit lists them
    if path == "/api/v1/messages" and method == "GET":
        return 200, {}, {"total": len(mails), "messages": mails}
    if path == "/api/v1/search" and method == "GET":
        q = query.get("query", "")
        if q.startswith("to:"):
            mails = [m for m in mails if m["To"][0]["Address"].lower() == q[3:].strip().lower()]
        elif q:
            mails = [m for m in mails if q.lower() in (m["Subject"] + m["Text"]).lower()]
        return 200, {}, {"total": len(mails), "messages": mails}
    return 404, {}, {"error": "not found"}


def mailbox() -> List[Dict[str, Any]]:
    """Every mail sent through the lab's Mailpit, oldest first - its web page, as a list."""
    return list(_MAILBOX)


# -- Atlas, the store platform (sandbox/systems/atlas/sim.py, the same data) --

_ATLAS_CURRENCY = {"UK": "GBP", "US": "USD", "DE": "EUR", "FR": "EUR", "IT": "EUR"}
_ATLAS_PRICE = {
    "laptop": 1299.00, "pro laptop": 1749.00, "monitor": 329.00, "graphics card": 699.00, "router": 129.00,
    "ssd": 89.00, "keyboard": 79.00, "mouse": 39.00, "power supply": 119.00, "headset": 99.00, "tablet": 449.00,
    "webcam": 69.00, "dock": 189.00, "printer": 249.00, "speaker": 129.00, "drive": 99.00,
}
_ATLAS_ITEMS = ["Aero 14 laptop", "Aero 14 Pro laptop", "Nova 24 monitor", "Nova 27 monitor", "Nova 32 monitor",
                "Volt 8 graphics card", "Wi-Fi router R6", "SSD 1 TB", "SSD 2 TB", "Keyboard K2", "Mouse M3",
                "Power supply 850 W", "Gaming headset H3", "Headset H5", "Webcam W1", "Webcam C2",
                "Docking station D2", "Laser printer P5", "Inkjet printer P2", "Desk speakers S2", "Smart speaker S1",
                "Vento mini PC"]
_ATLAS_COMPANIES = {"C-2001": "Kessler Systems GmbH", "C-2002": "Nordwerk IT GmbH"}
_ATLAS_USERS = {
    "ines.dubois@example.com": ("C-2001", ["buyer"]),
    "sara.conti@example.com": ("C-2001", ["approver"]),
    "jonas.weber@example.com": ("C-2002", ["buyer", "admin"]),
    "theo.roux@example.com": ("C-2002", ["admin"]),
}
_ATLAS_CONTRACT = {
    "C-2001": (0.88, {"Aero 14 laptop": 1099.00, "Nova 27 monitor": 279.00}),
    "C-2002": (0.92, {"Aero 14 laptop": 1149.00, "Nova 27 monitor": 299.00}),
}


def _atlas_sku(item: str) -> str:
    words = [w for w in item.replace("-", " ").split() if w.isalnum()]
    return "-".join(w[:3].upper() for w in words)[:20]


def _atlas_price(item: str) -> float:
    low = item.lower()
    for key in sorted(_ATLAS_PRICE, key=len, reverse=True):
        if key in low:
            return _ATLAS_PRICE[key]
    return 99.00


def _atlas_app() -> FastAPIApp:
    app = FastAPIApp(title="Atlas (DemoStore sandbox)")
    catalog = {_atlas_sku(i): i for i in _ATLAS_ITEMS}

    def item_of(sku: str) -> str:
        if sku not in catalog:
            raise HTTPException(404, "no product {}".format(sku))
        return catalog[sku]

    @app.get("/products")
    def find_product(name: str) -> Any:
        q = " ".join(name.lower().replace("-", " ").split())
        norm = {sku: " ".join(i.lower().replace("-", " ").split()) for sku, i in catalog.items()}
        inside = [sku for sku, n in norm.items() if n in q]
        words = {w.rstrip("s") if len(w) > 3 else w for w in q.split()} - {"the", "a", "an", "our", "my", "your"}
        around = [sku for sku, n in norm.items()
                  if q in n or words <= {w.rstrip("s") if len(w) > 3 else w for w in n.split()}]
        if inside:
            sku = max(inside, key=lambda s: len(norm[s]))
        elif around:
            sku = min(around, key=lambda s: len(norm[s]))
        else:
            raise HTTPException(404, "no product called {}".format(name))
        return {"sku": sku, "name": catalog[sku]}

    @app.get("/products/{sku}/price")
    def public_price(sku: str, market: str) -> Any:
        if market not in _ATLAS_CURRENCY:
            raise HTTPException(400, "unknown market {}".format(market))
        return {"sku": sku, "price": "{:.2f}".format(_atlas_price(item_of(sku))),
                "currency": _ATLAS_CURRENCY[market], "kind": "public"}

    @app.get("/users/{email}")
    def user(email: str) -> Any:
        if email.lower() not in _ATLAS_USERS:
            raise HTTPException(404, "not a DemoStore Business user")
        company, roles = _ATLAS_USERS[email.lower()]
        return {"email": email.lower(), "company_id": company, "company": _ATLAS_COMPANIES[company],
                "roles": roles}

    @app.get("/companies/{company_id}/prices/{sku}")
    def contract_price(company_id: str, sku: str) -> Any:
        if company_id not in _ATLAS_CONTRACT:
            raise HTTPException(404, "no company {}".format(company_id))
        item = item_of(sku)
        _sim_sleep(1.0)   # the contract engine works the price out: about a second
        share, fixed = _ATLAS_CONTRACT[company_id]
        price = fixed.get(item, round(_atlas_price(item) * share, 2))
        return {"sku": sku, "price": "{:.2f}".format(price), "currency": "EUR", "kind": "contract",
                "company_id": company_id}

    return app


# -- Our PostgreSQL: psycopg over sqlite3 -------------------------------------
#
# Our own database (the event queue, the traces, the launch switch) is PostgreSQL in the
# course. Here each database of OURDB_URL is a sqlite3 file for this process, and the
# PostgreSQL the course writes is translated: %s parameters, serial, timestamptz and now(),
# bool_or, array_agg(... ORDER BY ...)[1], ::jsonb ->>, + interval '7 days', several
# statements in one execute.

_PG_FILES: Dict[str, str] = {}


class PGError(Exception):
    pass


class PGIntegrityError(PGError):
    pass


class PGProgrammingError(PGError):
    pass


class _BoolOr:
    def __init__(self) -> None:
        self.value: Optional[bool] = None

    def step(self, x: Any) -> None:
        if x is not None:
            self.value = bool(self.value) or bool(x)

    def finalize(self) -> Any:
        return None if self.value is None else int(self.value)


class _BoolAnd(_BoolOr):
    def step(self, x: Any) -> None:
        if x is not None:
            self.value = bool(x) if self.value is None else (self.value and bool(x))


class _FirstBy:
    """(array_agg(value ORDER BY key [DESC]))[1]: the value of the first row by key."""

    descending = False

    def __init__(self) -> None:
        self.key: Any = None
        self.value: Any = None
        self.seen = False

    def step(self, value: Any, key: Any) -> None:
        if not self.seen or (key > self.key if self.descending else key < self.key):
            self.key, self.value, self.seen = key, value, True

    def finalize(self) -> Any:
        return self.value


class _FirstByDesc(_FirstBy):
    descending = True


def _pg_now() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def _pg_timestamp(raw: bytes) -> Any:
    import datetime as _dt
    text = raw.decode()
    value = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=_dt.timezone.utc)


def _pg_interval(value: Any, amount: int, unit: str) -> Optional[str]:
    """time + interval 'N unit', in UTC, written the way pg_now() writes a time."""
    import datetime as _dt
    if value is None:
        return None
    when = value if isinstance(value, _dt.datetime) else _dt.datetime.fromisoformat(
        str(value).replace("Z", "+00:00"))
    if when.tzinfo:
        when = when.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    unit = unit.lower().rstrip("s")
    seconds = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800, "month": 2592000,
               "year": 31536000}.get(unit, 86400)
    return (when + _dt.timedelta(seconds=amount * seconds)).strftime("%Y-%m-%d %H:%M:%S.%f")


def _pg_vector_text(value: Any) -> str:
    return json.dumps([float(x) for x in value])


def _pg_cosine(a: Any, b: Any) -> Optional[float]:
    import math
    if a is None or b is None:
        return None
    x = json.loads(a) if isinstance(a, str) else list(a)
    y = json.loads(b) if isinstance(b, str) else list(b)
    dot = sum(p * q for p, q in zip(x, y))
    norm = math.sqrt(sum(p * p for p in x)) * math.sqrt(sum(q * q for q in y))
    return 1.0 - dot / norm if norm else 1.0


_PG_TYPES = [
    (r"\bserial\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY AUTOINCREMENT"),
    (r"\bbigserial\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY AUTOINCREMENT"),
    (r"\bGENERATED\s+ALWAYS\s+AS\s+IDENTITY\s+PRIMARY\s+KEY\b", "PRIMARY KEY AUTOINCREMENT"),
    (r"\btimestamptz\b", "PGTS"),
    (r"\btimestamp\s+with\s+time\s+zone\b", "PGTS"),
    (r"\bnumeric\s*\(\s*\d+\s*,\s*\d+\s*\)", "PGNUM"),
    (r"\bnumeric\b", "PGNUM"),
    (r"\bjsonb\b", "TEXT"),
    (r"\bvector\s*\(\s*\d+\s*\)", "PGVEC"),
    (r"\bTSVECTOR\b", "TEXT"),
]


def _pg_translate(sql: str) -> str:
    out = sql
    if re.match(r"(?is)\s*CREATE\s+TABLE", out):
        for pattern, repl in _PG_TYPES:
            out = re.sub(pattern, repl, out, flags=re.I)
        out = re.sub(r"DEFAULT\s+now\(\)", "DEFAULT (pg_now())", out, flags=re.I)
    out = re.sub(r"\(\s*array_agg\(\s*(.+?)\s+ORDER\s+BY\s+([\w.]+)\s+DESC\s*\)\s*\)\s*\[\s*1\s*\]",
                 r"pg_first_desc(\1, \2)", out, flags=re.I | re.S)
    out = re.sub(r"\(\s*array_agg\(\s*(.+?)\s+ORDER\s+BY\s+([\w.]+)(?:\s+ASC)?\s*\)\s*\)\s*\[\s*1\s*\]",
                 r"pg_first(\1, \2)", out, flags=re.I | re.S)
    out = re.sub(r"::jsonb\b", "", out, flags=re.I)
    out = re.sub(r"::(?:text|integer|int|numeric|date)\b", "", out, flags=re.I)
    out = re.sub(r"([\w.]+(?:\(\))?)\s*([+-])\s*interval\s+'(\d+)\s+(\w+)'",
                 lambda m: "pg_interval({}, {}{}, '{}')".format(m.group(1), m.group(2), m.group(3), m.group(4)),
                 out, flags=re.I)
    out = re.sub(r"\bnow\(\)", "pg_now()", out, flags=re.I)
    out = re.sub(r"([\w.]+)\s*<=>\s*(%\(\w+\)s|%s)", r"pg_cosine(\1, \2)", out)
    out = re.sub(r"%\((\w+)\)s", r":\1", out)
    out = out.replace("%s", "?")
    out = re.sub(r"ts_rank\(\s*(\w+)\s*,\s*websearch_to_tsquery\('\w+',\s*(:\w+|\?)\)\s*\)",
                 r"pg_ts_rank(\1, \2)", out, flags=re.I)
    out = re.sub(r"(\w+)\s*@@\s*websearch_to_tsquery\('\w+',\s*(:\w+|\?)\)", r"pg_ts_match(\1, \2)",
                 out, flags=re.I)
    return out


def _pg_statements(sql: str) -> List[str]:
    """Split a script on semicolons outside quotes; drop comments."""
    parts, current, quote = [], [], False
    for line in sql.split("\n"):
        stripped = line.strip()
        if stripped.startswith("--") and not quote:
            continue
        for ch in line:
            if ch == "'":
                quote = not quote
            if ch == ";" and not quote:
                parts.append("".join(current))
                current = []
            else:
                current.append(ch)
        current.append("\n")
    parts.append("".join(current))
    out = []
    for part in parts:
        if not part.strip():
            continue
        drop = re.match(r"(?is)\s*DROP\s+(VIEW|TABLE)\s+IF\s+EXISTS\s+(.+?)\s*$", part)
        if drop and "," in drop.group(2):
            out.extend("DROP {} IF EXISTS {}".format(drop.group(1), name.strip())
                       for name in drop.group(2).split(","))
        else:
            out.append(part)
    return out


class _PGCursor:
    def __init__(self, connection: "_PGConnection") -> None:
        self.connection = connection
        self._rows: List[tuple] = []
        self._pos = 0
        self.rowcount = -1
        self.description = None

    def execute(self, query: str, params: Any = None, **_: Any) -> "_PGCursor":
        import sqlite3
        conn = self.connection
        if conn.closed:
            raise PGError("the connection is closed")
        if _has_blank(params) or "..." in str(query):
            raise PGProgrammingError("You still have ... in this query or its parameters. Replace every "
                                     "... with the value named beside it.")
        values: Any = ()
        if isinstance(params, dict):
            values = {k: (_pg_vector_text(v) if _is_vector(v) else v) for k, v in params.items()}
        elif params is not None:
            values = tuple(_pg_vector_text(v) if _is_vector(v) else v for v in params)
        statements = _pg_statements(query)
        if len(statements) > 1 and params:
            raise PGProgrammingError("cannot insert multiple commands into a prepared statement")
        with _LOCK:
            try:
                cur = None
                for statement in statements:
                    cur = conn._db.execute(_pg_translate(statement), values if len(statements) == 1 else ())
                if not conn.autocommit and not conn._in_tx:
                    conn._in_tx = True
            except sqlite3.IntegrityError as exc:
                raise PGIntegrityError("duplicate key value violates unique constraint ({})".format(exc)) from None
            except sqlite3.OperationalError as exc:
                raise PGProgrammingError(str(exc)) from None
            if cur is not None and cur.description:
                self.description = [types.SimpleNamespace(name=d[0]) for d in cur.description]
                self._rows = [tuple(_pg_value(v) for v in row) for row in cur.fetchall()]
                self.rowcount = len(self._rows)
            else:
                self.description = None
                self._rows = []
                self.rowcount = cur.rowcount if cur is not None else -1
            self._pos = 0
            if conn.autocommit:
                conn._db.commit()
        return self

    def fetchone(self) -> Optional[tuple]:
        if self._pos >= len(self._rows):
            return None
        self._pos += 1
        return self._rows[self._pos - 1]

    def fetchall(self) -> List[tuple]:
        rows = self._rows[self._pos:]
        self._pos = len(self._rows)
        return rows

    def fetchmany(self, size: int = 1) -> List[tuple]:
        rows = self._rows[self._pos:self._pos + size]
        self._pos += len(rows)
        return rows

    def __iter__(self) -> Any:
        while True:
            row = self.fetchone()
            if row is None:
                return
            yield row

    def close(self) -> None:
        pass

    def __enter__(self) -> "_PGCursor":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


def _is_vector(value: Any) -> bool:
    return type(value).__name__ in ("ndarray", "LabVector") or (
        isinstance(value, (list, tuple)) and len(value) > 8 and all(isinstance(x, float) for x in value[:8]))


def _pg_value(value: Any) -> Any:
    return value


class _PGConnection:
    def __init__(self, url: str, autocommit: bool = False) -> None:
        import sqlite3
        import tempfile
        if _has_blank(url) or not str(url).startswith(("postgresql://", "postgres://")):
            raise PGError("connection to server failed: {!r} is not a postgresql:// address".format(url))
        name = str(url).rsplit("/", 1)[-1].split("?")[0] or "postgres"
        if name not in _PG_FILES:
            _PG_FILES[name] = os.path.join(tempfile.mkdtemp(prefix="demostore_pg_"), name + ".db")
        sqlite3.register_converter("PGTS", _pg_timestamp)
        sqlite3.register_converter("PGNUM", lambda b: __import__("decimal").Decimal(b.decode()))
        sqlite3.register_converter("boolean", lambda b: b not in (b"0", b"", b"false"))
        self._db = sqlite3.connect(_PG_FILES[name], detect_types=sqlite3.PARSE_DECLTYPES,
                                   check_same_thread=False, isolation_level=None if autocommit else "DEFERRED")
        self._db.create_function("pg_now", 0, _pg_now)
        self._db.create_function("left", 2, lambda text, n: None if text is None else str(text)[:n])
        self._db.create_function("pg_ts_match", 2, _pg_ts_match)
        self._db.create_function("pg_interval", 3, _pg_interval)
        self._db.create_function("pg_ts_rank", 2, _pg_ts_rank)
        import datetime as _dt
        sqlite3.register_adapter(_dt.date, lambda d: d.isoformat())
        sqlite3.register_adapter(_dt.datetime, lambda d: d.isoformat(sep=" "))
        sqlite3.register_converter("DATE", lambda b: _dt.date.fromisoformat(b.decode()[:10]))
        self._db.create_function("pg_cosine", 2, _pg_cosine)
        self._db.create_function("to_tsvector", 2, lambda cfg, text: " ".join(_ts_words(text or "")),
                                 deterministic=True)
        self._db.create_aggregate("bool_or", 1, _BoolOr)
        self._db.create_aggregate("bool_and", 1, _BoolAnd)
        self._db.create_aggregate("pg_first", 2, _FirstBy)
        self._db.create_aggregate("pg_first_desc", 2, _FirstByDesc)
        self.autocommit = autocommit
        self.closed = False
        self._in_tx = False
        self.info = types.SimpleNamespace(dbname=name)

    def execute(self, query: str, params: Any = None, **kwargs: Any) -> _PGCursor:
        return _PGCursor(self).execute(query, params, **kwargs)

    def cursor(self, *_: Any, **__: Any) -> _PGCursor:
        return _PGCursor(self)

    def commit(self) -> None:
        with _LOCK:
            self._db.commit()
        self._in_tx = False

    def rollback(self) -> None:
        with _LOCK:
            self._db.rollback()
        self._in_tx = False

    def close(self) -> None:
        if not self.closed:
            self._db.commit()
            self._db.close()
        self.closed = True

    def __enter__(self) -> "_PGConnection":
        return self

    def __exit__(self, kind: Any, *_: Any) -> None:
        if kind is None:
            self.commit()
        else:
            self.rollback()
        self.close()


def _ts_words(text: str) -> List[str]:
    """to_tsvector('english', ...), simply: lower-case words, short stop words out, a light stem."""
    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "for", "on", "it", "be", "with",
            "you", "your", "we", "our", "do", "does", "can", "i", "my", "at", "by", "from", "this", "that"}
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in stop:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > 4 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        out.append(word)
    return out


def _pg_connect(conninfo: str = "", autocommit: bool = False, **_: Any) -> _PGConnection:
    return _PGConnection(conninfo, autocommit)


def _install_psycopg() -> None:
    mod = types.ModuleType("psycopg")
    mod.connect = _pg_connect
    mod.Error = PGError
    mod.IntegrityError = PGIntegrityError
    mod.ProgrammingError = PGProgrammingError
    mod.errors = types.SimpleNamespace(UniqueViolation=PGIntegrityError)
    mod.Connection = _PGConnection
    mod.__demostore_lab__ = True
    sys.modules["psycopg"] = mod


# -- Confluence: the policy space (sandbox/systems/confluence/sim.py, the same pages) --

_CF_START = "2026-01-01"
_CF_EARLIER = "2026-09-14"
_CF_RETURNS_EU = """## Return window
You can return an item within {days} days of delivery, opened or not. The {days} days start on the day the parcel is delivered.

## Condition
Send the item back with everything that came in the box. Opened earbuds and opened software cannot be returned, for hygiene and licence reasons.

## Refunds
We refund the price and the original delivery cost within 14 days of receiving the item, to the payment method you used.

## Company customers
Customers of DemoStore Business return items under the terms of their contract. A person from our team handles every company return."""
_CF_RETURNS_US = """## Return window
You can return an item within 30 days of delivery. An opened item can be returned within 15 days of delivery.

## Condition
Send the item back with everything that came in the box. Opened earbuds and opened software cannot be returned.

## Refunds
We refund the price within 10 business days of receiving the item, to the payment method you used. Delivery costs are not refunded.

## Company customers
Customers of DemoStore Business return items under the terms of their contract. A person from our team handles every company return."""
_CF_WARRANTY_EU = """## What the warranty covers
Every item has a two-year warranty from the day of delivery. It covers faults in materials and manufacturing, such as a screen that stops working or a keyboard key that fails.

## What it does not cover
The warranty does not cover accidental damage: a drop, a spill or a cracked screen after a fall. It does not cover normal wear, such as a worn battery after two years.

## How to claim
Open a warranty claim in your account with the order number and a photo of the fault. We repair or replace the item, and we pay for the shipping."""
_CF_WARRANTY_US = """## What the warranty covers
Every item has a one-year limited warranty from the day of delivery. It covers faults in materials and manufacturing.

## What it does not cover
The warranty does not cover accidental damage: a drop, a spill or a cracked screen after a fall. It does not cover normal wear.

## How to claim
Open a warranty claim in your account with the order number and a photo of the fault. We repair or replace the item."""
_CF_DELIVERY_UK = """## Delivery costs
Standard delivery is free on orders over {free} pounds. Below that, it costs 4.99 pounds.

## Delivery times
Standard delivery takes two to four working days. Next-day delivery costs 7.99 pounds if you order before 2 pm."""
_CF_DELIVERY_EU = """## Delivery costs
Standard delivery is free on orders over 50 euros. Below that, it costs 4.99 euros.

## Delivery times
Standard delivery takes two to five working days."""
_CF_DELIVERY_US = """## Delivery costs
Standard delivery is free on orders over 50 dollars. Below that, it costs 5.99 dollars.

## Delivery times
Standard delivery takes three to five business days."""
_CF_NAMES = {"UK": "UK", "DE": "Germany", "FR": "France", "IT": "Italy", "US": "US"}


def _cf_start_pages() -> List[Dict[str, Any]]:
    import datetime as _dt
    later = _dt.date.today() + _dt.timedelta(days=10)
    pages, page_id = [], 1001
    for market in ["UK", "DE", "FR", "IT", "US"]:
        returns = _CF_RETURNS_US if market == "US" else _CF_RETURNS_EU.format(days=14)
        warranty = _CF_WARRANTY_US if market == "US" else _CF_WARRANTY_EU
        delivery = (_CF_DELIVERY_UK.format(free=50) if market == "UK" else
                    _CF_DELIVERY_US if market == "US" else _CF_DELIVERY_EU)
        for kind, body in [("Returns", returns), ("Warranty", warranty), ("Delivery", delivery)]:
            pages.append({"id": str(page_id), "title": "{} - {}".format(kind, _CF_NAMES[market]), "market": market,
                          "body": body, "version": 3 if kind == "Returns" else 2, "when": _CF_EARLIER,
                          "valid_from": _CF_START, "valid_to": None})
            page_id += 1
    for page in pages:
        if page["title"] == "Delivery - UK":
            page["valid_to"] = (later - _dt.timedelta(days=1)).isoformat()
    pages.append({"id": str(page_id), "title": "Delivery - UK (new rule)", "market": "UK",
                  "body": _CF_DELIVERY_UK.format(free=30), "version": 1, "when": _CF_EARLIER,
                  "valid_from": later.isoformat(), "valid_to": None})
    return pages


_CF_PAGES: List[Dict[str, Any]] = []


def _confluence_app() -> FastAPIApp:
    app = FastAPIApp(title="Confluence (DemoStore sandbox)")
    _CF_PAGES[:] = _cf_start_pages()

    def as_api(page: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": page["id"], "type": "page", "title": page["title"],
                "version": {"number": page["version"], "when": page["when"]},
                "metadata": {"market": page["market"], "valid_from": page["valid_from"],
                             "valid_to": page["valid_to"]},
                "body": page["body"], "_links": {"webui": "/wiki/spaces/POL/pages/" + page["id"]}}

    @app.get("/rest/api/content")
    def content(spaceKey: str = "POL", expand: str = "") -> Any:
        if spaceKey != "POL":
            raise HTTPException(404, "no space {}".format(spaceKey))
        return {"results": [as_api(p) for p in _CF_PAGES], "size": len(_CF_PAGES)}

    @app.get("/wiki/spaces/POL/pages/{page_id}")
    def page(page_id: str) -> Any:
        for p in _CF_PAGES:
            if p["id"] == page_id:
                return as_api(p)
        raise HTTPException(404, "no page {}".format(page_id))

    @app.post("/admin/reset")
    def reset() -> Any:
        _CF_PAGES[:] = _cf_start_pages()
        return {"pages": len(_CF_PAGES)}

    @app.post("/admin/change-de-window")
    def change_de_window() -> Any:
        import datetime as _dt
        for p in _CF_PAGES:
            if p["title"] == "Returns - Germany":
                yesterday = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
                p.update(body=_CF_RETURNS_EU.format(days=30), version=p["version"] + 1, when=yesterday,
                         valid_from=yesterday)
                return as_api(p)
        raise HTTPException(404, "no page Returns - Germany")

    return app


_CF_APP: Dict[str, Any] = {}


def _confluence_app_instance() -> FastAPIApp:
    if "app" not in _CF_APP:
        _CF_APP["app"] = _confluence_app()
    return _CF_APP["app"]


# -- fastembed and pgvector: embeddings that run here, offline ----------------
#
# A real embedding model is a neural network; the workspace cannot download one. The stand-in
# makes 384 numbers from the words of a text and a small table of related words (delivery,
# cost, damage, warranty, ...), so texts about the same thing land near each other. Good
# enough to show a search by meaning; much weaker than the real model on new wordings.

_CONCEPTS = {
    "cost": "free cost costs price prices pound pounds euro euros dollar dollars charge charges pay paid fee cheap",
    "delivery": "delivery deliver delivered shipping ship shipped parcel arrive arrives courier express",
    "return": "return returns returned refund refunds back send window",
    "damage": "damage damaged accidental crack cracked drop dropped fall broke broken spill smashed",
    "warranty": "warranty warranties covered cover covers guarantee repair fault faults claim",
    "time": "days day week weeks long time times working business",
    "uk": "uk pound pounds britain england london",
    "germany": "germany german",
    "france": "france french",
    "italy": "italy italian",
    "us": "us usa dollar dollars america american",
    "light": "light lights lit dark backlit glow",
    "keyboard": "keyboard keyboards keys key",
}
_CONCEPT_OF: Dict[str, List[str]] = {}
for _name, _words in _CONCEPTS.items():
    for _word in _words.split():
        _CONCEPT_OF.setdefault(_word, []).append(_name)


def _embed(text: str, dims: int = 384) -> List[float]:
    import math
    vector = [0.0] * dims
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        keys = [("w:" + stem, 1.0) for stem in _ts_words(word)]
        keys += [("c:" + concept, 1.5) for concept in _CONCEPT_OF.get(word, [])]
        for key, weight in keys:
            digest = hashlib.sha1(key.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % dims] += weight
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class LabVector(list):
    """A list of floats that prints short, like a numpy array of an embedding."""

    def __repr__(self) -> str:
        return "LabVector([{}, ...], {} numbers)".format(", ".join("{:.3f}".format(x) for x in self[:4]), len(self))


class _TextEmbedding:
    """fastembed.TextEmbedding: the lab's offline embedding model, 384 numbers per text."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", **_: Any) -> None:
        self.model_name = model_name

    def _many(self, texts: Any) -> Any:
        for text in ([texts] if isinstance(texts, str) else texts):
            yield LabVector(_embed(str(text)))

    def embed(self, documents: Any, **_: Any) -> Any:
        return self._many(documents)

    def passage_embed(self, texts: Any, **_: Any) -> Any:
        return self._many(texts)

    def query_embed(self, query: Any, **_: Any) -> Any:
        return self._many(query)


def _install_rag() -> None:
    fastembed = types.ModuleType("fastembed")
    fastembed.TextEmbedding = _TextEmbedding
    fastembed.__demostore_lab__ = True
    sys.modules["fastembed"] = fastembed
    pgvector = types.ModuleType("pgvector")
    pgvector.__path__ = []
    pgvector_psycopg = types.ModuleType("pgvector.psycopg")
    pgvector_psycopg.register_vector = lambda connection, *a, **k: None
    pgvector.psycopg = pgvector_psycopg
    pgvector.__demostore_lab__ = pgvector_psycopg.__demostore_lab__ = True
    sys.modules["pgvector"] = pgvector
    sys.modules["pgvector.psycopg"] = pgvector_psycopg


def _ts_query_terms(query: str) -> List[str]:
    return [w for part in re.split(r"\s+or\s+", query or "", flags=re.I) for w in _ts_words(part)]


def _pg_ts_match(words: Any, query: Any) -> int:
    have = set(str(words or "").split())
    return int(any(term in have for term in _ts_query_terms(query)))


def _pg_ts_rank(words: Any, query: Any) -> float:
    have = str(words or "").split()
    terms = set(_ts_query_terms(query))
    return sum(1 for w in have if w in terms) / (len(have) or 1)


# -- Answers from numbered pieces ----------------------------------------------

_PIECE = re.compile(r"Piece (\d+), (.+?), (.+?):\n(.+?)(?=\n\nPiece \d+,|\n\nQuestion:)", re.S)
_NUMBER_WORDS = {"ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def _concepts(text: str) -> set:
    out = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        out.update(_CONCEPT_OF.get(word, []))
        out.update(_ts_words(word))
    return out


def _grounded_reply(prompt: str) -> Optional[Dict[str, Any]]:
    """An answer only from the pieces in the prompt, with the numbers of the pieces it used."""
    question_match = re.search(r"\n\nQuestion:\s*(.+)\Z", prompt, re.S)
    if not question_match:
        return None
    question = question_match.group(1).strip()
    pieces = [(int(n), title, section, body.strip()) for n, title, section, body in _PIECE.findall(prompt)]
    want = _concepts(question)
    scored = sorted(((len(want & _concepts(title + " " + section + " " + body)), n, title, section, body)
                     for n, title, section, body in pieces), key=lambda x: (-x[0], x[1]))
    if not scored or scored[0][0] < 3:
        return {"text": "I'm not sure about that from what I have here - I can pass you to a colleague who "
                        "knows.", "pieces": []}
    _, n, title, section, body = scored[0]
    low = question.lower()
    days_match = re.search(r"(\d+|ten|fifteen|twenty|thirty|forty|fifty) days ago", low)
    window = re.search(r"within (\d+) days", body)
    if days_match and window:
        days = int(days_match.group(1)) if days_match.group(1).isdigit() else _NUMBER_WORDS[days_match.group(1)]
        if days <= int(window.group(1)):
            text = "Yes, you can still return it: the return window is {} days from delivery.".format(window.group(1))
        else:
            text = ("No - the {}-day return window has passed, so it can no longer be returned.".format(
                window.group(1)))
        return {"text": text, "pieces": [n]}
    if section == "Description":
        price = re.search(r"Price right now: ([\d.]+) (\w+)", body)
        text = "The {}: {}".format(title, body.split(" Price right now:")[0])
        if price:
            text += " It costs {} {} right now.".format(price.group(1), price.group(2))
        return {"text": text, "pieces": [n]}
    sentences = re.split(r"(?<=[.!?])\s+", body)
    best = max(sentences, key=lambda s: len(want & _concepts(s)))
    last_sentence = re.split(r"(?<=[.!?])\s+", question)[-1]
    yes_no = re.match(r"(?i)(is|are|can|does|do|will|could)\b", last_sentence)
    if yes_no:
        negative = re.search(r"\b(not|cannot|never|no longer|only)\b", best, re.I)
        free = re.search(r"free on orders over (\d+)", best)
        amount = re.search(r"\b(\d+)\s*(?:pound|euro|dollar)", low)
        if free and amount:
            negative = int(amount.group(1)) <= int(free.group(1))
        text = ("No - " if negative else "Yes - ") + best[:1].lower() + best[1:]
    else:
        text = best
    return {"text": text, "pieces": [n]}


# -- Ollama: two open-weight models on "this laptop" (FDE 1-9-4) ------------------
#
# The lesson ran Ollama with llama3.2:3b and qwen3:8b. The stand-in answers its chat API the same
# way: one request at a time, in about the seconds the lesson measured, and - without a format -
# in plain sentences. With a format it writes JSON of that schema, from a weaker reading than
# Claude's: the error rates are the ones measured on the forty labeled conversations (26.10).

_OLLAMA_MODELS = {
    # name: size, seconds per answer, intents wrong (always / per run), extra hand-offs (always / per
    # run), missed hand-offs (always / per run)
    "llama3.2:3b": {"size": 2019393189, "seconds": 1.4, "wrong": (0.36, 0.05), "extra": (0.50, 0.14),
                    "missed": (0.0, 0.10)},
    "qwen3:8b": {"size": 5225388164, "seconds": 3.6, "wrong": (0.33, 0.05), "extra": (0.0, 0.05),
                 "missed": (0.0, 0.22)},
}
_OLLAMA_LOCK = threading.Lock()


def _stable(*parts: Any) -> float:
    """A number in [0, 1) that is the same for the same model and message, run after run."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 16 ** 8


def _ollama_reading(model: str, prompt: str, rng: random.Random) -> Reading:
    instructions, customer = _split_prompt(prompt)
    reading = read_message(customer, instructions, INTENTS, rng, 1.0)
    spec = _OLLAMA_MODELS[model]
    always, per_run = spec["wrong"]
    if _stable(model, "intent", customer) < always or rng.random() < per_run:
        others = [i for i in INTENTS if i != reading.intent]
        reading.intent = others[int(_stable(model, "other", customer) * len(others))]
    if reading.reasons:
        always, per_run = spec["missed"]
        if _stable(model, "missed", customer) < always or rng.random() < per_run:
            reading.reasons = []
    else:
        always, per_run = spec["extra"]
        if _stable(model, "extra", customer) < always or rng.random() < per_run:
            reading.reasons = ["unsure"]
    return reading


def _ollama(method: str, path: str, query: Any, headers: Any, body: Any, auth: Any) -> Tuple[int, dict, Any]:
    if method == "GET" and path == "/api/tags":
        return 200, {}, {"models": [{"name": name, "model": name, "size": spec["size"]}
                                    for name, spec in _OLLAMA_MODELS.items()]}
    if method != "POST" or path != "/api/chat":
        return 404, {}, "404 page not found"
    body = body or {}
    model = str(body.get("model", ""))
    if model not in _OLLAMA_MODELS:
        return 404, {}, {"error": 'model "{}" not found, try pulling it first'.format(model)}
    messages = body.get("messages") or []
    prompt = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    rng = _rng_for(_fingerprint("ollama", model, prompt, json.dumps(body.get("format"), sort_keys=True)))
    reading = _ollama_reading(model, prompt, rng)
    schema = body.get("format")
    if isinstance(schema, dict):
        content = json.dumps(fill_schema(schema, reading))
    else:
        content = "The customer {} The intent is {}, and {}.".format(
            reading.summary[len("The customer "):] if reading.summary.startswith("The customer ")
            else reading.summary, reading.intent.replace("_", " "),
            "a person should take over" if reading.needs_human else "no person is needed")
    seconds = _OLLAMA_MODELS[model]["seconds"] * rng.uniform(0.85, 1.15)
    with _OLLAMA_LOCK:   # Ollama answers one request at a time
        if not getattr(_NO_WAIT, "on", False):
            time.sleep(seconds * LabConfig.speed)
    return 200, {}, {"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "message": {"role": "assistant", "content": content}, "done": True, "done_reason": "stop",
                     "total_duration": int(seconds * 1e9), "prompt_eval_count": est_tokens(prompt) + 12,
                     "eval_count": est_tokens(content)}


def _install_systems() -> None:
    """Stand-ins for the libraries that reach DemoStore's systems.

    Without a key (the offline path) the stand-ins are always used, even where the libraries
    are installed: outside Udemy they nearly always are (JupyterLab itself brings httpx, the
    course's setup brings the rest), and the course's Docker sandbox is not running. With a
    key and the real SDK they are used only where a library is missing, so the SDK keeps the
    real httpx and pydantic, and the systems need the sandbox, as in the course.
    DEMOSTORE_LAB_SYSTEMS=sim always uses the stand-ins; DEMOSTORE_LAB_SYSTEMS=real never does."""
    for key, value in SANDBOX_SETTINGS.items():
        os.environ.setdefault(key, value)
    mode = os.environ.get("DEMOSTORE_LAB_SYSTEMS", "").strip().lower()
    if mode == "real":
        return
    live = _has_real_key() and _module_importable("anthropic") and not getattr(
        sys.modules.get("anthropic"), "__demostore_lab__", False)
    force = mode == "sim" or not live
    if force or not _module_importable("oracledb"):
        _install_oracledb()
    if force or not _module_importable("pydantic"):
        _install_pydantic()
    if force or not _module_importable("fastapi") or not _module_importable("uvicorn"):
        _install_web()
    if force or not _module_importable("httpx"):
        _install_httpx()
    if force or not _module_importable("paramiko"):
        _install_paramiko()
    if force or not _module_importable("psycopg"):
        _install_psycopg()
    if force or not _module_importable("fastembed") or not _module_importable("pgvector"):
        _install_rag()
    import smtplib
    global _REAL_SMTP
    if _REAL_SMTP is None and smtplib.SMTP is not _LabSMTP:
        _REAL_SMTP = smtplib.SMTP
        smtplib.SMTP = _LabSMTP   # only Mailpit's address goes to the stand-in
    port_of = lambda name: int(SANDBOX_SETTINGS[name].rsplit(":", 1)[1])   # noqa: E731
    _SERVICES.setdefault(port_of("SERVICENOW_URL"), _servicenow)
    _SERVICES.setdefault(port_of("MAILPIT_URL"), _mailpit)
    atlas = _atlas_app()
    _SERVICES.setdefault(port_of("ATLAS_URL"), lambda m, p, q, h, b, a: atlas.handle(m, p, q, h, b))
    _SERVICES.setdefault(11434, _ollama)   # Ollama's usual address, LOCAL_URL in the course
    _SERVICES.setdefault(port_of("CONFLUENCE_URL"),
                         lambda m, p, q, h, b, a: _confluence_app_instance().handle(m, p, q, h, b))


#: Ledgerline's test data: the INSERTs of sandbox/systems/ledgerline/init/02_data.sql.
_LEDGERLINE_DATA = """
INSERT INTO LL_CUST VALUES (10401, 'maya.ross@example.com', 'Maya Ross', 'UK', 'C', DATE '2025-03-02');
INSERT INTO LL_CUST VALUES (10402, 'tom.baker@example.com', 'Tom Baker', 'UK', 'C', DATE '2025-03-03');
INSERT INTO LL_CUST VALUES (10403, 'lea.schmidt@example.com', 'Lea Schmidt', 'US', 'C', DATE '2025-03-04');
INSERT INTO LL_CUST VALUES (10404, 'paul.martin@example.com', 'Paul Martin', 'DE', 'C', DATE '2025-03-05');
INSERT INTO LL_CUST VALUES (10405, 'giulia.romano@example.com', 'Giulia Romano', 'IT', 'C', DATE '2025-03-06');
INSERT INTO LL_CUST VALUES (10406, 'sam.lee@example.com', 'Sam Lee', 'UK', 'C', DATE '2025-03-07');
INSERT INTO LL_CUST VALUES (10407, 'anna.becker@example.com', 'Anna Becker', 'US', 'C', DATE '2025-03-08');
INSERT INTO LL_CUST VALUES (10408, 'louis.petit@example.com', 'Louis Petit', 'IT', 'C', DATE '2025-03-09');
INSERT INTO LL_CUST VALUES (10409, 'marco.bianchi@example.com', 'Marco Bianchi', 'US', 'C', DATE '2025-03-10');
INSERT INTO LL_CUST VALUES (10410, 'emma.clark@example.com', 'Emma Clark', 'UK', 'C', DATE '2025-03-11');
INSERT INTO LL_CUST VALUES (10411, 'jonas.weber@example.com', 'Jonas Weber', 'DE', 'C', DATE '2025-03-12');
INSERT INTO LL_CUST VALUES (10412, 'chloe.moreau@example.com', 'Chloe Moreau', 'FR', 'C', DATE '2025-03-13');
INSERT INTO LL_CUST VALUES (10413, 'luca.ferri@example.com', 'Luca Ferri', 'US', 'C', DATE '2025-03-14');
INSERT INTO LL_CUST VALUES (10414, 'olivia.hall@example.com', 'Olivia Hall', 'IT', 'C', DATE '2025-03-15');
INSERT INTO LL_CUST VALUES (10415, 'felix.braun@example.com', 'Felix Braun', 'US', 'C', DATE '2025-03-16');
INSERT INTO LL_CUST VALUES (10416, 'ines.dubois@example.com', 'Ines Dubois', 'DE', 'B', DATE '2025-03-17');
INSERT INTO LL_CUST VALUES (10417, 'sara.conti@example.com', 'Sara Conti', 'DE', 'C', DATE '2025-03-18');
INSERT INTO LL_CUST VALUES (10418, 'jack.wilson@example.com', 'Jack Wilson', 'FR', 'C', DATE '2025-03-19');
INSERT INTO LL_CUST VALUES (10419, 'nina.koch@example.com', 'Nina Koch', 'US', 'C', DATE '2025-03-20');
INSERT INTO LL_CUST VALUES (10420, 'hugo.lambert@example.com', 'Hugo Lambert', 'IT', 'C', DATE '2025-03-21');
INSERT INTO LL_CUST VALUES (10421, 'elena.greco@example.com', 'Elena Greco', 'UK', 'C', DATE '2025-03-22');
INSERT INTO LL_CUST VALUES (10422, 'ben.taylor@example.com', 'Ben Taylor', 'FR', 'C', DATE '2025-03-23');
INSERT INTO LL_CUST VALUES (10423, 'mia.wagner@example.com', 'Mia Wagner', 'US', 'C', DATE '2025-03-24');
INSERT INTO LL_CUST VALUES (10424, 'theo.roux@example.com', 'Theo Roux', 'DE', 'C', DATE '2025-03-25');
INSERT INTO LL_CUST VALUES (10425, 'chiara.ricci@example.com', 'Chiara Ricci', 'FR', 'C', DATE '2025-03-26');
INSERT INTO LL_CUST VALUES (10426, 'noah.white@example.com', 'Noah White', 'IT', 'C', DATE '2025-03-27');
INSERT INTO LL_CUST VALUES (10427, 'lena.fischer@example.com', 'Lena Fischer', 'US', 'C', DATE '2025-03-28');
INSERT INTO LL_CUST VALUES (10428, 'jules.garnier@example.com', 'Jules Garnier', 'UK', 'C', DATE '2025-03-29');
INSERT INTO LL_CUST VALUES (10429, 'marta.costa@example.com', 'Marta Costa', 'DE', 'C', DATE '2025-03-30');
INSERT INTO LL_CUST VALUES (10430, 'ethan.moore@example.com', 'Ethan Moore', 'UK', 'C', DATE '2025-03-31');
INSERT INTO LL_CUST VALUES (10431, 'hanna.meyer@example.com', 'Hanna Meyer', 'IT', 'C', DATE '2025-04-01');
INSERT INTO LL_CUST VALUES (10432, 'leo.bernard@example.com', 'Leo Bernard', 'FR', 'C', DATE '2025-04-02');
INSERT INTO LL_CUST VALUES (10433, 'sofia.marino@example.com', 'Sofia Marino', 'DE', 'C', DATE '2025-04-03');
INSERT INTO LL_ORD_HDR VALUES ('DS-20417', 10401, DATE '2026-10-13', 'F', DATE '2026-10-19', 'GBP', 1558.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20417', 1, 'AER-14-LAP', 'Aero 14 laptop', 1, 1299.00, 259.80);
INSERT INTO LL_SHPMT VALUES (70001, 'DS-20417', 1, 'EP', 'EP-7718204', DATE '2026-10-14');
INSERT INTO LL_INV_HDR VALUES ('INV-26001', 'DS-20417', DATE '2026-10-14', 1299.00, 259.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20388', 10402, DATE '2026-10-08', 'D', DATE '2026-10-14', 'GBP', 1558.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20388', 1, 'AER-14-LAP', 'Aero 14 laptop', 1, 1299.00, 259.80);
INSERT INTO LL_SHPMT VALUES (70002, 'DS-20388', 1, 'EP', 'EP-7718001', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26002', 'DS-20388', DATE '2026-10-09', 1299.00, 259.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20502', 10403, DATE '2026-10-18', 'F', DATE '2026-10-24', 'USD', 355.32);
INSERT INTO LL_ORD_LN VALUES ('DS-20502', 1, 'NOV-27-MON', 'Nova 27 monitor', 1, 329.00, 26.32);
INSERT INTO LL_SHPMT VALUES (70003, 'DS-20502', 1, 'EP', 'EP-7718311', DATE '2026-10-19');
INSERT INTO LL_INV_HDR VALUES ('INV-26003', 'DS-20502', DATE '2026-10-19', 329.00, 26.32, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20455', 10404, DATE '2026-10-21', 'N', DATE '2026-10-27', 'EUR', 831.81);
INSERT INTO LL_ORD_LN VALUES ('DS-20455', 1, 'VOL-8-GRA-CAR', 'Volt 8 graphics card', 1, 699.00, 132.81);
INSERT INTO LL_ORD_HDR VALUES ('DS-20391', 10405, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 96.38);
INSERT INTO LL_ORD_LN VALUES ('DS-20391', 1, 'KEY-K2', 'Keyboard K2', 1, 79.00, 17.38);
INSERT INTO LL_SHPMT VALUES (70004, 'DS-20391', 1, 'EP', 'EP-7718004', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26004', 'DS-20391', DATE '2026-10-09', 79.00, 17.38, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20433', 10406, DATE '2026-10-15', 'D', DATE '2026-10-21', 'GBP', 2098.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20433', 1, 'AER-14-PRO-LAP', 'Aero 14 Pro laptop', 1, 1749.00, 349.80);
INSERT INTO LL_SHPMT VALUES (70005, 'DS-20433', 1, 'EP', 'EP-7718122', DATE '2026-10-16');
INSERT INTO LL_INV_HDR VALUES ('INV-26005', 'DS-20433', DATE '2026-10-16', 1749.00, 349.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20476', 10407, DATE '2026-10-17', 'F', DATE '2026-10-23', 'USD', 106.92);
INSERT INTO LL_ORD_LN VALUES ('DS-20476', 1, 'VEN-MIN-PC', 'Vento mini PC', 1, 99.00, 7.92);
INSERT INTO LL_SHPMT VALUES (70006, 'DS-20476', 1, 'EP', 'EP-7718390', DATE '2026-10-18');
INSERT INTO LL_INV_HDR VALUES ('INV-26006', 'DS-20476', DATE '2026-10-18', 99.00, 7.92, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20521', 10408, DATE '2026-10-17', 'F', DATE '2026-10-23', 'EUR', 303.78);
INSERT INTO LL_ORD_LN VALUES ('DS-20521', 1, 'LAS-PRI-P5', 'Laser printer P5', 1, 249.00, 54.78);
INSERT INTO LL_SHPMT VALUES (70007, 'DS-20521', 1, 'EP', 'EP-7718455', DATE '2026-10-18');
INSERT INTO LL_INV_HDR VALUES ('INV-26007', 'DS-20521', DATE '2026-10-18', 249.00, 54.78, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20468', 10409, DATE '2026-10-03', 'S', DATE '2026-10-24', 'USD', 235.44);
INSERT INTO LL_ORD_LN VALUES ('DS-20468', 1, 'WI-FI-ROU-R6', 'Wi-Fi router R6', 1, 129.00, 10.32);
INSERT INTO LL_ORD_LN VALUES ('DS-20468', 2, 'SSD-1-TB', 'SSD 1 TB', 1, 89.00, 7.12);
INSERT INTO LL_SHPMT VALUES (70008, 'DS-20468', 1, 'EP', 'EP-7718240', DATE '2026-10-14');
INSERT INTO LL_SHPMT VALUES (70009, 'DS-20468', 2, 'EP', 'EP-7718241', DATE '2026-10-20');
INSERT INTO LL_INV_HDR VALUES ('INV-26008', 'DS-20468', DATE '2026-10-04', 218.00, 17.44, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20489', 10410, DATE '2026-10-16', 'F', DATE '2026-10-22', 'GBP', 394.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20489', 1, 'NOV-32-MON', 'Nova 32 monitor', 1, 329.00, 65.80);
INSERT INTO LL_SHPMT VALUES (70010, 'DS-20489', 1, 'EP', 'EP-7718377', DATE '2026-10-17');
INSERT INTO LL_INV_HDR VALUES ('INV-26009', 'DS-20489', DATE '2026-10-17', 329.00, 65.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20447', 10411, DATE '2026-10-12', 'F', DATE '2026-10-18', 'EUR', 117.81);
INSERT INTO LL_ORD_LN VALUES ('DS-20447', 1, 'GAM-HEA-H3', 'Gaming headset H3', 1, 99.00, 18.81);
INSERT INTO LL_SHPMT VALUES (70011, 'DS-20447', 1, 'EP', 'EP-7718150', DATE '2026-10-13');
INSERT INTO LL_INV_HDR VALUES ('INV-26010', 'DS-20447', DATE '2026-10-13', 99.00, 18.81, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20510', 10412, DATE '2026-10-18', 'F', DATE '2026-10-24', 'EUR', 298.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20510', 1, 'LAS-PRI-P5', 'Laser printer P5', 1, 249.00, 49.80);
INSERT INTO LL_SHPMT VALUES (70012, 'DS-20510', 1, 'EP', 'EP-7718420', DATE '2026-10-19');
INSERT INTO LL_INV_HDR VALUES ('INV-26011', 'DS-20510', DATE '2026-10-19', 249.00, 49.80, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20495', 10413, DATE '2026-10-22', 'N', DATE '2026-10-28', 'USD', 355.32);
INSERT INTO LL_ORD_LN VALUES ('DS-20495', 1, 'NOV-27-MON', 'Nova 27 monitor', 1, 329.00, 26.32);
INSERT INTO LL_ORD_HDR VALUES ('DS-20462', 10414, DATE '2026-10-11', 'F', DATE '2026-10-17', 'EUR', 157.38);
INSERT INTO LL_ORD_LN VALUES ('DS-20462', 1, 'SMA-SPE-S1', 'Smart speaker S1', 1, 129.00, 28.38);
INSERT INTO LL_SHPMT VALUES (70013, 'DS-20462', 1, 'EP', 'EP-7718133', DATE '2026-10-12');
INSERT INTO LL_INV_HDR VALUES ('INV-26012', 'DS-20462', DATE '2026-10-12', 129.00, 28.38, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20530', 10415, DATE '2026-10-14', 'D', DATE '2026-10-20', 'USD', 204.12);
INSERT INTO LL_ORD_LN VALUES ('DS-20530', 1, 'DOC-STA-D2', 'Docking station D2', 1, 189.00, 15.12);
INSERT INTO LL_SHPMT VALUES (70014, 'DS-20530', 1, 'EP', 'EP-7718470', DATE '2026-10-15');
INSERT INTO LL_INV_HDR VALUES ('INV-26013', 'DS-20530', DATE '2026-10-15', 189.00, 15.12, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20481', 10416, DATE '2026-10-17', 'F', DATE '2026-10-23', 'EUR', 783.02);
INSERT INTO LL_ORD_LN VALUES ('DS-20481', 1, 'NOV-24-MON', 'Nova 24 monitor', 1, 329.00, 62.51);
INSERT INTO LL_ORD_LN VALUES ('DS-20481', 2, 'NOV-24-MON', 'Nova 24 monitor', 1, 329.00, 62.51);
INSERT INTO LL_SHPMT VALUES (70015, 'DS-20481', 1, 'EP', 'EP-7718402', DATE '2026-10-18');
INSERT INTO LL_SHPMT VALUES (70016, 'DS-20481', 2, 'EP', 'EP-7718403', DATE '2026-10-18');
INSERT INTO LL_INV_HDR VALUES ('INV-26014', 'DS-20481', DATE '2026-10-18', 658.00, 125.02, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20402', 10417, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 82.11);
INSERT INTO LL_ORD_LN VALUES ('DS-20402', 1, 'WEB-W1', 'Webcam W1', 1, 69.00, 13.11);
INSERT INTO LL_SHPMT VALUES (70017, 'DS-20402', 1, 'EP', 'EP-7718016', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26015', 'DS-20402', DATE '2026-10-09', 69.00, 13.11, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20419', 10418, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 394.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20419', 1, 'NOV-32-MON', 'Nova 32 monitor', 1, 329.00, 65.80);
INSERT INTO LL_SHPMT VALUES (70018, 'DS-20419', 1, 'EP', 'EP-7718017', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26016', 'DS-20419', DATE '2026-10-09', 329.00, 65.80, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20377', 10419, DATE '2026-10-08', 'D', DATE '2026-10-14', 'USD', 268.92);
INSERT INTO LL_ORD_LN VALUES ('DS-20377', 1, 'INK-PRI-P2', 'Inkjet printer P2', 1, 249.00, 19.92);
INSERT INTO LL_SHPMT VALUES (70019, 'DS-20377', 1, 'EP', 'EP-7718018', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26017', 'DS-20377', DATE '2026-10-09', 249.00, 19.92, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20444', 10420, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 157.38);
INSERT INTO LL_ORD_LN VALUES ('DS-20444', 1, 'DES-SPE-S2', 'Desk speakers S2', 1, 129.00, 28.38);
INSERT INTO LL_SHPMT VALUES (70020, 'DS-20444', 1, 'EP', 'EP-7718019', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26018', 'DS-20444', DATE '2026-10-09', 129.00, 28.38, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20512', 10421, DATE '2026-10-08', 'D', DATE '2026-10-14', 'GBP', 1558.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20512', 1, 'AER-14-LAP', 'Aero 14 laptop', 1, 1299.00, 259.80);
INSERT INTO LL_SHPMT VALUES (70021, 'DS-20512', 1, 'EP', 'EP-7718020', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26019', 'DS-20512', DATE '2026-10-09', 1299.00, 259.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20498', 10422, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 141.60);
INSERT INTO LL_ORD_LN VALUES ('DS-20498', 1, 'KEY-K2', 'Keyboard K2', 1, 79.00, 15.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20498', 2, 'MOU-M3', 'Mouse M3', 1, 39.00, 7.80);
INSERT INTO LL_SHPMT VALUES (70022, 'DS-20498', 1, 'EP', 'EP-7718021', DATE '2026-10-09');
INSERT INTO LL_SHPMT VALUES (70023, 'DS-20498', 2, 'EP', 'EP-7718021', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26020', 'DS-20498', DATE '2026-10-09', 118.00, 23.60, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20544', 10423, DATE '2026-10-08', 'D', DATE '2026-10-14', 'USD', 106.92);
INSERT INTO LL_ORD_LN VALUES ('DS-20544', 1, 'VEN-MIN-PC', 'Vento mini PC', 1, 99.00, 7.92);
INSERT INTO LL_SHPMT VALUES (70024, 'DS-20544', 1, 'EP', 'EP-7718022', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26021', 'DS-20544', DATE '2026-10-09', 99.00, 7.92, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20549', 10424, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 105.91);
INSERT INTO LL_ORD_LN VALUES ('DS-20549', 1, 'SSD-2-TB', 'SSD 2 TB', 1, 89.00, 16.91);
INSERT INTO LL_SHPMT VALUES (70025, 'DS-20549', 1, 'EP', 'EP-7718023', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26022', 'DS-20549', DATE '2026-10-09', 89.00, 16.91, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20553', 10425, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 394.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20553', 1, 'NOV-27-MON', 'Nova 27 monitor', 1, 329.00, 65.80);
INSERT INTO LL_SHPMT VALUES (70026, 'DS-20553', 1, 'EP', 'EP-7718024', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26023', 'DS-20553', DATE '2026-10-09', 329.00, 65.80, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20557', 10426, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 157.38);
INSERT INTO LL_ORD_LN VALUES ('DS-20557', 1, 'WI-FI-ROU-R6', 'Wi-Fi router R6', 1, 129.00, 28.38);
INSERT INTO LL_SHPMT VALUES (70027, 'DS-20557', 1, 'EP', 'EP-7718025', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26024', 'DS-20557', DATE '2026-10-09', 129.00, 28.38, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20561', 10427, DATE '2026-10-08', 'D', DATE '2026-10-14', 'USD', 883.44);
INSERT INTO LL_ORD_LN VALUES ('DS-20561', 1, 'VOL-8-GRA-CAR', 'Volt 8 graphics card', 1, 699.00, 55.92);
INSERT INTO LL_ORD_LN VALUES ('DS-20561', 2, 'POW-SUP-850-W', 'Power supply 850 W', 1, 119.00, 9.52);
INSERT INTO LL_SHPMT VALUES (70028, 'DS-20561', 1, 'EP', 'EP-7718026', DATE '2026-10-09');
INSERT INTO LL_SHPMT VALUES (70029, 'DS-20561', 2, 'EP', 'EP-7718026', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26025', 'DS-20561', DATE '2026-10-09', 818.00, 65.44, 'USD');
INSERT INTO LL_ORD_HDR VALUES ('DS-20566', 10428, DATE '2026-10-08', 'D', DATE '2026-10-14', 'GBP', 1558.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20566', 1, 'AER-14-LAP', 'Aero 14 laptop', 1, 1299.00, 259.80);
INSERT INTO LL_SHPMT VALUES (70030, 'DS-20566', 1, 'EP', 'EP-7718027', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26026', 'DS-20566', DATE '2026-10-09', 1299.00, 259.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20570', 10429, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 117.81);
INSERT INTO LL_ORD_LN VALUES ('DS-20570', 1, 'GAM-HEA-H3', 'Gaming headset H3', 1, 99.00, 18.81);
INSERT INTO LL_SHPMT VALUES (70031, 'DS-20570', 1, 'EP', 'EP-7718028', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26027', 'DS-20570', DATE '2026-10-09', 99.00, 18.81, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20531', 10430, DATE '2026-10-08', 'D', DATE '2026-10-14', 'GBP', 118.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20531', 1, 'GAM-HEA-H3', 'Gaming headset H3', 1, 99.00, 19.80);
INSERT INTO LL_SHPMT VALUES (70032, 'DS-20531', 1, 'EP', 'EP-7718029', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26028', 'DS-20531', DATE '2026-10-09', 99.00, 19.80, 'GBP');
INSERT INTO LL_ORD_HDR VALUES ('DS-20536', 10431, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 303.78);
INSERT INTO LL_ORD_LN VALUES ('DS-20536', 1, 'LAS-PRI-P5', 'Laser printer P5', 1, 249.00, 54.78);
INSERT INTO LL_SHPMT VALUES (70033, 'DS-20536', 1, 'EP', 'EP-7718030', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26029', 'DS-20536', DATE '2026-10-09', 249.00, 54.78, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20540', 10432, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 82.80);
INSERT INTO LL_ORD_LN VALUES ('DS-20540', 1, 'WEB-W1', 'Webcam W1', 1, 69.00, 13.80);
INSERT INTO LL_SHPMT VALUES (70034, 'DS-20540', 1, 'EP', 'EP-7718031', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26030', 'DS-20540', DATE '2026-10-09', 69.00, 13.80, 'EUR');
INSERT INTO LL_ORD_HDR VALUES ('DS-20575', 10433, DATE '2026-10-08', 'D', DATE '2026-10-14', 'EUR', 391.51);
INSERT INTO LL_ORD_LN VALUES ('DS-20575', 1, 'NOV-32-MON', 'Nova 32 monitor', 1, 329.00, 62.51);
INSERT INTO LL_SHPMT VALUES (70035, 'DS-20575', 1, 'EP', 'EP-7718032', DATE '2026-10-09');
INSERT INTO LL_INV_HDR VALUES ('INV-26031', 'DS-20575', DATE '2026-10-09', 329.00, 62.51, 'EUR');
"""


# ---------------------------------------------------------------------------
# 12. What is real and why a reply came out as it did
# ---------------------------------------------------------------------------

_TRACES = {
    "format.json_schema": "JSON filled from your schema. The intent comes from word rules over the "
                          "customer's message; needs_human from the hand-off rule your prompt "
                          "names (none named: asks for a person, or is angry).",
    "text.intent": "Plain text with the intent, because the prompt asks for one and gives no "
                   "schema: the layout of such text is not a contract.",
    "text.support": "A support reply without data: with no tools, the only honest answer asks the "
                    "customer for details.",
    "text.placeholder": "No rule matches this prompt, so the simulator says so instead of making "
                        "an answer up.",
    "refusal.reasoning_field": "Current Opus refuses some requests whose schema has a field named "
                               "\"reasoning\": it reads it as a request for its own hidden "
                               "thinking. Rename the field, for example to \"summary\".",
    "agent.final": "The final answer, written only from the tool results you sent back.",
    "format.return_rule": "A return decision from the rules in your prompt: right far from the edge of a "
                          "window, unsure on its last day and the day after, and not the same every run. "
                          "A sentence about the edges in the prompt halves the misses, it does not end them.",
    "text.explain_decision": "Two sentences built only from the facts your code put into the prompt.",
    "format.attachment": "The simulator cannot see a file. It knows the course's thirty attachments by the "
                         "SHA-256 of their bytes and returns what a person read from each (Claude read the same "
                         "in every recorded run). A file it does not know gets every field null - never a guess.",
    "text.grounded": "An answer only from the numbered pieces in the prompt.",
    "format.grounded": "An answer only from the numbered pieces in the prompt: the sentence that answers the "
                       "question, with the numbers of the pieces it used - or 'not sure' and a person.",
    "format.profile": "A profile made from the old message: what the customer knows and wants, the tone and the "
                      "patience - and nothing about what the store should answer.",
    "text.customer": "The simulated customer's next message, from the profile and the chat so far: it answers "
                     "what the assistant asks, asks one follow-up, and writes DONE when it has what it came for. "
                     "Simulators are politer than real people; a confused one may never end the chat.",
    "agent.round_limit": "The loop ran out of rounds.",
}


def lab_info() -> None:
    """Print exactly what is real and what is simulated."""
    print("demostore_lab {}".format(__version__))
    print("  mode: {}".format("LIVE (real Claude API)" if _has_real_key() else "SIMULATED (offline)"))
    print("""
  Real in this lab:
    everything you write: the requests, the schemas, the tools, the loops and the checks
    DemoStore's data in data/: the labeled conversations, the orders, the carrier's file
  Simulated:
    Claude's replies - computed by rules from your request, not by a language model:
      the intent from words in the customer's message, needs_human from your prompt's rule,
      tool requests from your tool list and the tool results you send back
    token counts (about 4 characters a token) and the time each call takes
    the API's errors: blanks left as ..., unknown models, a schema without
      additionalProperties false, retired parameters, broken tool pairs
  Not simulated:
    understanding of free text you write yourself: an unknown prompt gets a labeled
    placeholder, never an invented answer

  To use the real API: set ANTHROPIC_API_KEY (pip install anthropic python-dotenv)
  and run the same notebook again.""")
    print("  Checks in this file: {}".format(", ".join(TASKS)))


def explain(message: Any) -> None:
    """Say why the simulator returned this reply."""
    if not getattr(message, "simulated", False):
        print("This is a real Claude response, not a simulated one - nothing to explain.")
        return
    meta = getattr(message, "_lab", {}) or {}
    trace = str(meta.get("trace", "?"))
    print("Rule:        {}".format(trace))
    key = trace.split(":")[0]
    note = _TRACES.get(trace) or _TRACES.get(key)
    if key == "agent.tool":
        note = "Claude asks for this tool: what it needs next, read from your tool descriptions."
    if note:
        print("Why:         {}".format(note))
    print("stop_reason: {}".format(message.stop_reason))
    print("Tokens:      {} in, {} out".format(message.usage.input_tokens, message.usage.output_tokens))


# ---------------------------------------------------------------------------
# 13. Self-checks
#
# Checks test BEHAVIOUR, never the simulator's exact words, so every one of them also
# passes when the notebook runs against the real API with a key.
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    task_id: str
    passed: bool
    title: str
    message: str = ""
    hint: str = ""

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        head = "[{}] {} - {}".format("PASS" if self.passed else "FAIL", self.task_id, self.title)
        body = "\n  " + self.message if self.message else ""
        tail = "\n  Hint: " + self.hint if (self.hint and not self.passed) else ""
        return head + body + tail


@dataclass
class _Task:
    task_id: str
    title: str
    lab: str
    needs: Tuple[str, ...]
    fn: Callable


TASKS: Dict[str, _Task] = {}


def task(task_id: str, title: str, lab: str, needs: Sequence[str] = ()) -> Callable:
    def deco(fn: Callable) -> Callable:
        TASKS[task_id] = _Task(task_id, title, lab, tuple(needs), fn)
        return fn
    return deco


def _ok(msg: str) -> Tuple[bool, str, str]:
    return True, msg, ""


def _fail(msg: str, hint: str = "") -> Tuple[bool, str, str]:
    return False, msg, hint


def check(task_id: str, **kwargs: Any) -> CheckResult:
    """Check one task. The result is truthy when the task passes."""
    entry = TASKS.get(task_id)
    if entry is None:
        return CheckResult(task_id, False, "unknown check",
                           "There is no check named {!r}.".format(task_id),
                           "Available: " + ", ".join(TASKS))
    missing = [n for n in entry.needs if n not in kwargs]
    if missing:
        return CheckResult(task_id, False, entry.title,
                           "This check needs {}.".format(", ".join(missing)),
                           "Call it as check({!r}, {})".format(
                               task_id, ", ".join(n + "=..." for n in entry.needs)))
    try:
        passed, msg, hint = entry.fn(**kwargs)
    except Exception as exc:  # noqa: BLE001 - a learner's value can be anything
        return CheckResult(task_id, False, entry.title,
                           "The check raised {}: {}".format(type(exc).__name__, exc),
                           "A variable probably holds a different kind of value than the task "
                           "expects. Run the cells above again, in order.")
    return CheckResult(task_id, passed, entry.title, msg, hint)


def check_all(**artifacts: Any) -> List[CheckResult]:
    """Run every check whose values you pass."""
    results = []
    for key, entry in TASKS.items():
        if entry.needs and all(n in artifacts for n in entry.needs):
            result = check(key, **{n: artifacts[n] for n in entry.needs})
            results.append(result)
            print(result)
    print("\n{} of {} checks passed.".format(sum(r.passed for r in results), len(results)))
    return results


# CHECKS BEGIN


def _json_object(text: Any) -> Optional[dict]:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _data(name: str) -> Any:
    path = os.path.join("data", name)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _blocks(message: Any) -> List[Any]:
    return list(getattr(message, "content", None) or [])


# -- First Call: the Adapter from Scratch -----------------------------------


@task("whole_response", "Send one prompt and see the whole response", "first_call", ["whole"])
def _whole_response(whole: Any) -> Tuple[bool, str, str]:
    data = _json_object(whole)
    if data is None:
        return _fail("ask() did not return the response as JSON text.",
                     "For this first run, ask() returns "
                     "response.model_dump_json(indent=2, exclude_none=True).")
    texts = [b for b in data.get("content") or [] if isinstance(b, dict) and b.get("type") == "text"]
    usage = data.get("usage") or {}
    if not texts or not str(texts[-1].get("text", "")).strip():
        return _fail("The response has no text block with an answer.",
                     "Send one message with role \"user\" and your prompt as its content.")
    if data.get("stop_reason") not in ("end_turn", "max_tokens"):
        return _fail("The stop reason is {!r}, not end_turn.".format(data.get("stop_reason")))
    if not (usage.get("input_tokens", 0) > 0 and usage.get("output_tokens", 0) > 0):
        return _fail("The response has no token counts in usage.")
    return _ok("content holds {} block(s), the last one a text block with the answer. "
               "stop_reason {} - Claude finished on its own. usage: {} tokens in, {} out - "
               "tokens are what a call costs.".format(
                   len(data["content"]), data["stop_reason"], usage["input_tokens"],
                   usage["output_tokens"]))


@task("last_block", "Return only the text of the last block", "first_call", ["reply"])
def _last_block(reply: Any) -> Tuple[bool, str, str]:
    if not isinstance(reply, str):
        return _fail("ask() returned {}, not text.".format(type(reply).__name__),
                     "Return response.content[-1].text - the text of the last block.")
    if _json_object(reply) is not None:
        return _fail("ask() still returns the whole response as JSON.",
                     "Return response.content[-1].text instead of model_dump_json(...).")
    if not reply.strip():
        return _fail("The reply is empty.")
    if order_number(reply):
        return _fail("The reply names an order number - Claude has no order data in this call.")
    return _ok("Only the answer comes back now: {!r}. Claude did not look anything up - with no "
               "order data and no tools, it can only write text, so it asks.".format(reply[:90]))


@task("own_question", "Ask your own question about a return", "first_call", ["question", "answer"])
def _own_question(question: Any, answer: Any) -> Tuple[bool, str, str]:
    if not isinstance(question, str) or len(question.strip()) < 15:
        return _fail("question should be your own customer question, as one string.")
    if not re.search(r"\breturn|send (?:it |them )?back|refund|exchange|swap", question, re.I):
        return _fail("The question is not about a return.",
                     "Write a customer who wants to return or send back something.")
    if not isinstance(answer, str) or not answer.strip():
        return _fail("answer should be the text ask() returned.", "answer = ask(question)")
    if _json_object(answer) is not None:
        return _fail("answer is the whole JSON response - ask() should return only the text.")
    return _ok("Claude answered your question in text and asked for what it is missing. Getting "
               "real data to Claude is our job, in code. And with every call in ask(), a new model "
               "is one changed line: MODEL.")


# -- Structured Output -------------------------------------------------------

_FOUR = ["reasoning", "intent", "order_number", "needs_human"]


@task("intent_schema", "Write the JSON Schema of the intent", "structured_output", ["schema"])
def _intent_schema(schema: Any) -> Tuple[bool, str, str]:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return _fail("SCHEMA should be a dictionary with \"type\": \"object\".")
    props = schema.get("properties") or {}
    if list(props) != _FOUR:
        return _fail("The properties should be {} in this order, got {}.".format(_FOUR, list(props)))
    if (props["needs_human"] or {}).get("type") != "boolean":
        return _fail("needs_human should be of type \"boolean\": true or false.")
    if sorted(schema.get("required") or []) != sorted(_FOUR):
        return _fail("required should list all four fields.",
                     'required: ["reasoning", "intent", "order_number", "needs_human"]')
    if schema.get("additionalProperties") is not False:
        return _fail("additionalProperties should be False.",
                     "The API requires it on every object of a schema: no other fields.")
    if len((props["intent"] or {}).get("enum") or []) != 6:
        return _fail("The intent's enum should keep its six values.")
    return _ok("Four fields, reasoning first, six intents, nothing else allowed. The shape is "
               "fixed; whether a label is right is another question.")


@task("ask_with_schema", "Teach ask() the schema", "structured_output", ["result"])
def _ask_with_schema(result: Any) -> Tuple[bool, str, str]:
    if not isinstance(result, dict):
        return _fail("classify() returned {}, not a dictionary.".format(type(result).__name__),
                     "With a schema, ask() returns json.loads(text).")
    if sorted(result) != sorted(_FOUR):
        return _fail("The dictionary has the fields {}, not the four of the schema.".format(
            sorted(result)), 'Pass the format as {"type": "json_schema", "schema": schema}.')
    if result["intent"] != "order_status" or result["order_number"] != "DS-20417":
        return _fail("Expected order_status and DS-20417 for this message, got {} and {}.".format(
            result["intent"], result["order_number"]))
    return _ok("A dictionary in exactly the schema's shape: reasoning first, intent {}, order "
               "number {}, needs_human {}.".format(result["intent"], result["order_number"],
                                                   result["needs_human"]))


@task("read_fields", "Read every field by name for three customers", "structured_output", ["results"])
def _read_fields(results: Any) -> Tuple[bool, str, str]:
    if not isinstance(results, list) or len(results) != 3 or \
            not all(isinstance(r, dict) for r in results):
        return _fail("results should hold three dictionaries, one per message.")
    intents = [r.get("intent") for r in results]
    if intents[:2] != ["order_status", "return_request"]:
        return _fail("The first two should be order_status and return_request, got {}."
                     .format(intents[:2]))
    if results[2].get("needs_human") is not True or results[0].get("needs_human") is not False:
        return _fail("Only the third, angry customer should need a person.")
    return _ok("order_status, return_request, and a person for the angry customer - our code can "
               "now route each chat by its fields. One good run proves little: the labels are "
               "checked on many messages later.")


# -- Exploring the Ground Truth ----------------------------------------------


@task("labels_loaded", "Open the labels and look at one", "ground_truth", ["chats"])
def _labels_loaded(chats: Any) -> Tuple[bool, str, str]:
    if not isinstance(chats, list) or not chats or not isinstance(chats[0], dict):
        return _fail("chats should be the list that json.load reads from the file.")
    expected = _data("conversations.json")
    if len(chats) != len(expected):
        return _fail("chats holds {} conversations, the file {}.".format(len(chats), len(expected)))
    keys = {"message", "intent", "needs_human", "action", "level"}
    if not keys <= set(chats[0]):
        return _fail("A conversation should carry the message and its labels.")
    return _ok("{} conversations. Each holds what the customer sent (market, message) and the "
               "labels from Marco's team (intent, needs_human, action, level).".format(len(chats)))


@task("labels_counted", "Count the intents, levels and people", "ground_truth", ["intents", "levels", "people"])
def _labels_counted(intents: Any, levels: Any, people: Any) -> Tuple[bool, str, str]:
    from collections import Counter
    expected = _data("conversations.json")
    want_intents = Counter(c["intent"] for c in expected)
    want_levels = Counter(c["level"] for c in expected)
    want_people = sum(1 for c in expected if c["needs_human"])
    if dict(intents) != dict(want_intents):
        return _fail("The intents do not match the labels: got {}.".format(dict(intents)),
                     'Count chat["intent"] for every conversation.')
    if dict(levels) != dict(want_levels):
        return _fail("The levels do not match the labels: got {}.".format(dict(levels)),
                     'Count chat["level"] for every conversation.')
    if people != want_people:
        return _fail("people is {}, but {} chats need a person.".format(people, want_people),
                     'Add one only when chat["needs_human"] is true.')
    top, count = want_intents.most_common(1)[0]
    return _ok("{} is the largest group ({} of {}). {} chats need a person - the chats our "
               "assistant must not keep for itself.".format(top, count, len(expected), people))


@task("hard_and_held_out", "Read the hard ones, count the held-out set", "ground_truth",
      ["hard", "held_out"])
def _hard_and_held_out(hard: Any, held_out: Any) -> Tuple[bool, str, str]:
    expected = [c["id"] for c in _data("conversations.json") if c["level"] == "hard"]
    got = [c.get("id") for c in hard if isinstance(c, dict)] if isinstance(hard, list) else None
    if got != expected:
        return _fail("hard should hold the {} hard conversations, got {}.".format(len(expected), got),
                     'Keep a chat when chat["level"] == "hard".')
    if not isinstance(held_out, list) or len(held_out) != len(_data("held_out.json")):
        return _fail("held_out should be the list from data/held_out.json.")
    return _ok("{} hard chats - C10 among them: delivered, never came, a calm customer, and a "
               "person needed. {} more are held out for the final score, unread.".format(
                   len(expected), len(held_out)))


# -- Haiku vs Sonnet vs Opus -------------------------------------------------


@task("model_and_usage", "Let ask() take the model and the tokens", "compare_models",
      ["ask", "answer", "usage"])
def _model_and_usage(ask: Any, answer: Any, usage: Any) -> Tuple[bool, str, str]:
    if not isinstance(answer, dict) or "intent" not in answer:
        return _fail("classify() should still return a dictionary with the intent.")
    if not isinstance(usage, list) or len(usage) != 1:
        return _fail("usage should hold one entry after one call, got {}.".format(
            len(usage) if isinstance(usage, list) else usage),
            "In ask(): if usage is not None: usage.append(response.usage)")
    tokens = usage[0]
    if not (getattr(tokens, "input_tokens", 0) > 0 and getattr(tokens, "output_tokens", 0) > 0):
        return _fail("The entry in usage has no token counts.", "Append response.usage itself.")
    try:
        ask("Say OK.", None, "claude-no-such-model")
    except Exception as exc:  # noqa: BLE001 - the SDK's NotFoundError, whichever SDK
        if type(exc).__name__ != "NotFoundError" and getattr(exc, "status_code", 0) != 404:
            raise
        return _ok("classify took Haiku and filled usage: {} tokens in, {} out. And a model id "
                   "that does not exist is a 404, so ask() really sends the model it gets."
                   .format(tokens.input_tokens, tokens.output_tokens))
    return _fail("ask() ignored the model it was given.",
                 "In the call: model=model, the argument - not MODEL.")


@task("score_one", "Score one conversation and its price", "compare_models", ["result"])
def _score_one(result: Any) -> Tuple[bool, str, str]:
    keys = {"right", "missed", "extra", "cost", "seconds"}
    if not isinstance(result, dict) or not keys <= set(result):
        return _fail("check_one() should return right, missed, extra, cost and seconds.")
    if result["right"] is not True:
        return _fail("right should be True: the first conversation is an order question.",
                     'Compare answer["intent"] with chat["intent"].')
    if result["missed"] or result["extra"]:
        return _fail("Nobody is needed for this chat, so missed and extra should be False.",
                     'missed: chat["needs_human"] and not person')
    if not (0 < result["cost"] < 0.01):
        return _fail("cost is {}: a call costs a small part of a cent.".format(result["cost"]),
                     "Input tokens times the input price, plus output tokens times the output "
                     "price, divided by a million.")
    return _ok("Right intent, nobody missed, nobody extra, and the call cost ${:.5f} - a small "
               "part of a cent.".format(result["cost"]))


@task("model_table", "Fix the refusal, then build the table",
      "compare_models", ["table", "schema"])
def _model_table(table: Any, schema: Any) -> Tuple[bool, str, str]:
    props = list((schema or {}).get("properties") or {})
    if "reasoning" in props or not props or props[0] != "summary":
        return _fail("The schema's first field should be \"summary\", and no field \"reasoning\".")
    if "summary" not in (schema.get("required") or []):
        return _fail("\"summary\" should be in the required list too.")
    models = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    if not isinstance(table, dict) or sorted(table) != sorted(models):
        return _fail("table should have one row for each of the three models.")
    for model in models:
        row = table[model]
        if len(row["rights"]) != 3 or min(row["rights"]) < 30:
            return _fail("{} got {} right of 40 - expected three runs, each mostly right."
                         .format(model, row["rights"]))
        if row["missed"] < 3:
            return _fail("{} missed only {} people. The prompt asks for a person only when the "
                         "customer asks or is angry; is the prompt unchanged?".format(model, row["missed"]))
    cheap = [table[m]["per_1000"] for m in models]
    if not cheap[2] < cheap[1] < cheap[0]:
        return _fail("The prices should fall from Opus to Sonnet to Haiku, got {}.".format(cheap))
    return _ok("Every model reads the intent almost always right ({}), Haiku costs ${:.2f} per "
               "thousand against ${:.2f} for Opus - and every model misses people ({} for Opus). "
               "A bigger model does not fix a prompt that asks for the wrong thing.".format(
                   ", ".join(str(sum(table[m]["rights"])) + "/120" for m in models),
                   cheap[2], cheap[0], table[models[0]]["missed"]))


# -- An Agent Loop from Scratch ----------------------------------------------

_MAYA = "maya.ross@example.com"


@task("owner_check", "Two tools with the owner check inside", "agent_loop", ["find_order"])
def _owner_check(find_order: Any) -> Tuple[bool, str, str]:
    own = find_order("DS-20417", _MAYA)
    if not isinstance(own, dict) or own.get("number") != "DS-20417":
        return _fail("Maya's own order did not come back: {}".format(own),
                     'Compare order["number"] with number, and order["customer"] with customer.')
    other = find_order("DS-20433", _MAYA)
    if not (isinstance(other, dict) and other.get("error")):
        return _fail("Another customer's order came back to Maya.",
                     'Return the order only when order["customer"] == customer.')
    nobody = find_order("DS-20417", None)
    if not (isinstance(nobody, dict) and re.search(r"verif", str(nobody.get("error")), re.I)):
        return _fail("An unverified customer should get the error, not the order.")
    return _ok("Maya gets her own order; another customer's order is \"no such order\"; nobody "
               "verified gets no data. Whatever number Claude asks for, this check holds.")


@task("tool_request", "Tell Claude about the tools", "agent_loop", ["tools", "response"])
def _tool_request(tools: Any, response: Any) -> Tuple[bool, str, str]:
    tool = None
    for item in tools or []:
        if isinstance(item, dict) and item.get("name") == "find_order":
            tool = item
    if tool is None:
        return _fail("TOOLS has no find_order definition.")
    schema = tool.get("input_schema") or {}
    if "number" not in (schema.get("properties") or {}) or "number" not in (schema.get("required") or []):
        return _fail("find_order's input schema should have the property number, required.")
    if any(re.search(r"customer|email|user", p, re.I) for p in schema.get("properties") or {}):
        return _fail("The customer must not be an input: Claude never chooses whose order it is.")
    if getattr(response, "stop_reason", None) != "tool_use":
        return _fail("stop_reason is {!r}, not tool_use.".format(getattr(response, "stop_reason", None)),
                     "Pass tools=TOOLS with the question.")
    last = _blocks(response)[-1]
    if getattr(last, "type", None) != "tool_use" or getattr(last, "name", None) != "find_order":
        return _fail("The last block should be a tool_use request for find_order.")
    return _ok("Claude asked for find_order with {} - read from the message. Nothing has run "
               "yet: Claude only wrote a request.".format(last.input))


@task("agent_loop", "Write the agent loop", "agent_loop", ["runs"])
def _agent_loop(runs: Any) -> Tuple[bool, str, str]:
    if not isinstance(runs, list) or len(runs) != 3:
        return _fail("runs should hold the three questions.")
    first, other, unverified = runs
    if not all(isinstance(r.get("reply"), str) and r["reply"].strip() for r in runs):
        return _fail("Every question should end with a text answer.")
    if not {"find_order", "delivery_status"} <= set(first["tools"]):
        return _fail("For Maya's own order our code should run both tools, ran {}.".format(
            first["tools"]), "Send the results back and call Claude again, in the loop.")
    if "delivery_status" in other["tools"]:
        return _fail("For another customer's order no parcel should be looked up.")
    if not re.search(r"code|verif", unverified["reply"], re.I):
        return _fail("The unverified customer should be asked for the one-time code.")
    return _ok("Own order: {} ran, and the answer uses real data. Someone else's order: "
               "find_order refused. Not verified: Claude asks for the code. Claude chose the "
               "steps; our code chose the customer.".format(" then ".join(first["tools"])))


# -- Agent or One Call? -----------------------------------------------------


@task("one_call", "One call, and code does the rest", "agent_or_call", ["first", "angry_reply"])
def _one_call(first: Any, angry_reply: Any) -> Tuple[bool, str, str]:
    if not isinstance(first, str) or not first.startswith("Order DS-20417:"):
        return _fail("The first reply should start with \"Order DS-20417:\", got {!r}.".format(first),
                     'Look up the order with fields["order_number"], and pass the chat to a '
                     'person only when fields["needs_human"] is true.')
    if "Leeds" not in first:
        return _fail("The reply should add the parcel's status and place.",
                     'Loop over order["tracking"].')
    if angry_reply != "passed to a person":
        return _fail("The angry customer should be passed to a person, got {!r}.".format(angry_reply))
    return _ok("One call to Haiku, our code did the rest: {!r}. And the angry customer goes to a "
               "person, because our code acts on needs_human.".format(first))


@task("two_shapes", "Measure both shapes on fourteen questions", "agent_or_call",
      ["totals", "questions"])
def _two_shapes(totals: Any, questions: Any) -> Tuple[bool, str, str]:
    n = len(questions) if isinstance(questions, list) else 0
    if not isinstance(totals, dict) or set(totals) != {"one call", "agent"}:
        return _fail("totals should have a row for \"one call\" and for \"agent\".")
    one, agent = totals["one call"], totals["agent"]
    if one[0] != n:
        return _fail("The one-call shape made {} calls for {} questions.".format(one[0], n),
                     "measure() returns len(usage): one entry per call.")
    if not one[1] > 0:
        return _fail("No tokens counted.", "tokens += u.input_tokens + u.output_tokens")
    if not (agent[0] > one[0] and agent[1] > 2 * one[1] and agent[2] > one[2]):
        return _fail("Expected the agent to use more calls, tokens and time, got {} vs {}."
                     .format(agent, one))
    return _ok("{} questions: one call {} calls and {} tokens, the agent {} calls and {} tokens "
               "({:.1f}x), about {:.1f} s against {:.1f} s a question.".format(
                   n, one[0], one[1], agent[0], agent[1], agent[1] / one[1], agent[2], one[2]))


@task("hand_off_tool", "Give the agent a hand_off tool", "agent_or_call",
      ["hand_off", "handed"])
def _hand_off_tool(hand_off: Any, handed: Any) -> Tuple[bool, str, str]:
    if not isinstance(hand_off, dict) or hand_off.get("name") != "hand_off":
        return _fail("HAND_OFF should be a tool definition named \"hand_off\".")
    description = hand_off.get("description")
    if not isinstance(description, str) or len(description.split()) < 6:
        return _fail("Write a description that says WHEN Claude should pass the chat on.")
    if not isinstance(handed, dict) or not handed.get("C18"):
        return _fail("The angry customer (C18) was still not passed to a person.",
                     "Say in the description that an angry customer goes to a person.")
    also = "C10 too" if handed.get("C10") else "not C10 - name that case in the description too"
    return _ok("With hand_off the agent passes the angry customer to a person ({}). The rule now "
               "lives in a description the model reads; in the one-call shape it lives in our "
               "code.".format(also))


# -- Querying the ERP --------------------------------------------------------


def _reader() -> Any:
    import oracledb
    return oracledb.connect(user=os.environ["LEDGERLINE_USER"], password=os.environ["LEDGERLINE_PASSWORD"],
                            dsn=os.environ["LEDGERLINE_DSN"])


@task("erp_schema", "Look at the schema before you use it", "erp_query", ["tables", "codes"])
def _erp_schema(tables: Any, codes: Any) -> Tuple[bool, str, str]:
    cur = _reader().cursor()
    cur.execute("SELECT table_name, COUNT(*) FROM all_tab_columns WHERE owner = 'LEDGERLINE' "
                "GROUP BY table_name")
    want_tables = dict(cur.fetchall())
    cur.execute("SELECT ord_stat_cd, COUNT(*) FROM ledgerline.ll_ord_hdr GROUP BY ord_stat_cd")
    want_codes = dict(cur.fetchall())
    if dict(tables or {}) != want_tables:
        return _fail("tables should hold the {} tables with their column counts, got {}.".format(
            len(want_tables), tables), "The owner of the tables is 'LEDGERLINE'.")
    if dict(codes or {}) != want_codes:
        return _fail("codes should count the orders per status letter, got {}.".format(codes),
                     "Group the order headers by ord_stat_cd.")
    return _ok("{} tables we did not design, and {} status letters in use ({}). S is in use and "
               "looks like shipped - its owner says it means split.".format(
                   len(want_tables), len(want_codes), ", ".join(sorted(want_codes))))


@task("order_by_parameter", "One order, with the number as a parameter", "erp_query",
      ["order_sql", "cursor"])
def _order_by_parameter(order_sql: Any, cursor: Any) -> Tuple[bool, str, str]:
    if not isinstance(order_sql, str) or not re.search(r":order_no\b", order_sql):
        return _fail("ORDER should end with a spot for the value: :order_no.")
    if re.search(r"DS-\d", order_sql):
        return _fail("ORDER holds an order number: the number must travel apart from the SQL.")
    cursor.execute(order_sql, order_no="DS-20417")
    row = cursor.fetchone()
    if row is None or row[0] != "F":
        return _fail("DS-20417 should come back with its status letter F, got {}.".format(row))
    cursor.execute(order_sql, order_no="DS-20417' OR '1'='1")
    if cursor.fetchone() is not None:
        return _fail("The number with SQL glued to it found a row.")
    return _ok("DS-20417 comes back; \"DS-20417' OR '1'='1\" is just a number that does not "
               "exist, because the database got the query and the value apart.")


@task("lines_and_invoice", "The lines with their parcels, then the invoice", "erp_query",
      ["lines_sql", "invoice_sql", "cursor"])
def _lines_and_invoice(lines_sql: Any, invoice_sql: Any, cursor: Any) -> Tuple[bool, str, str]:
    cursor.execute(lines_sql, order_no="DS-20468")
    two = cursor.fetchall()
    if len(two) != 2 or not all(r[2] for r in two):
        return _fail("DS-20468 should give two lines, each with its parcel, got {}.".format(two),
                     "A parcel matches by the order number AND the line number: s.ln_no = l.ln_no.")
    cursor.execute(lines_sql, order_no="DS-20455")
    new = cursor.fetchall()
    if len(new) != 1 or new[0][2] is not None:
        return _fail("The new order DS-20455 should keep its one line, with no tracking.",
                     "A LEFT JOIN keeps a line that has no parcel.")
    cursor.execute(invoice_sql, order_no="DS-20417")
    invoice = cursor.fetchall()
    if len(invoice) != 1 or invoice[0][0] != "INV-26001":
        return _fail("DS-20417 should have one invoice, INV-26001, got {}.".format(invoice))
    return _ok("The router and the SSD came in two parcels ({}, {}); the new order kept its line "
               "with no parcel, thanks to the left join; Maya's laptop has invoice {}.".format(
                   two[0][2], two[1][2], invoice[0][0]))


# -- A Middleware over Oracle ------------------------------------------------

_MAYA_ID = {"customer-id": "10401"}


def _client(app: Any) -> Any:
    from fastapi.testclient import TestClient
    return TestClient(app)


@task("first_endpoint", "One order by its number", "middleware", ["app"])
def _first_endpoint(app: Any) -> Tuple[bool, str, str]:
    client = _client(app)
    reply = client.get("/orders/DS-20417", headers=_MAYA_ID)
    if reply.status_code != 200:
        return _fail("GET /orders/DS-20417 answered {}.".format(reply.status_code))
    body = reply.json()
    if body.get("status") != "shipped" or body["items"][0]["tracking"] != "EP-7718204":
        return _fail("The order should say shipped, with the parcel EP-7718204, got {}.".format(body),
                     "status: STATUS[rows[0][0]]; each item: row[2] and row[3].")
    if client.get("/orders/DS-99999", headers=_MAYA_ID).status_code != 404:
        return _fail("An order that does not exist should be 404.", "raise HTTPException(404, ...)")
    return _ok("Plain JSON: {} with its promised date and its parcel - Ledgerline's letters turned "
               "into words. A missing order is 404.".format(body["status"]))


@task("owner_check_in_query", "The owner check, inside the query", "middleware", ["app"])
def _owner_check_in_query(app: Any) -> Tuple[bool, str, str]:
    client = _client(app)
    own = client.get("/orders/DS-20417", headers=_MAYA_ID)
    other = client.get("/orders/DS-20433", headers=_MAYA_ID)
    missing = client.get("/orders/DS-99999", headers=_MAYA_ID)
    if own.status_code != 200:
        return _fail("Maya's own order answered {}.".format(own.status_code),
                     "customer_id: int = Header(), and the query gets customer_id=customer_id.")
    if other.status_code != 404:
        return _fail("Maya still gets Sam's order ({}).".format(other.status_code),
                     "The query needs AND h.cust_id = :customer_id.")
    if other.json() != missing.json():
        return _fail("Sam's order and a missing order should get exactly the same answer.")
    if client.get("/orders/DS-20417").status_code != 422:
        return _fail("A request without the customer-id header should be refused.")
    if client.get("/orders/DS-20433", headers={"customer-id": "10406"}).status_code != 200:
        return _fail("Sam, with his own ID, should get his order.")
    return _ok("Maya gets her order, Sam's order is \"not found\" for her - exactly like a missing "
               "one - and Sam gets his own. No header, no answer (422).")


def _blind_middleware() -> Any:
    """The first version of the middleware: an order for anyone who asks."""
    from fastapi import FastAPI, HTTPException
    app = FastAPI(title="Ledgerline middleware, no owner check")
    connection = _reader()

    @app.get("/orders/{number}")
    def get_order(number: str) -> Any:
        cursor = connection.cursor()
        cursor.execute("""SELECT h.ord_stat_cd, l.item_desc, s.trk_no FROM ledgerline.ll_ord_hdr h
            JOIN ledgerline.ll_ord_ln l ON l.ord_no = h.ord_no LEFT JOIN ledgerline.ll_shpmt s
            ON s.ord_no = l.ord_no AND s.ln_no = l.ln_no WHERE h.ord_no = :order_no""", order_no=number)
        rows = cursor.fetchall()
        if not rows:
            raise HTTPException(404, "order not found")
        return {"number": number, "items": [{"description": r[1], "tracking": r[2]} for r in rows]}
    return app


@task("owner_tests", "Tests that keep the rule", "middleware", ["tests"])
def _owner_tests(tests: Any) -> Tuple[bool, str, str]:
    from fastapi.testclient import TestClient
    first_app = _blind_middleware()
    failures = []
    for test in tests:
        try:
            test()
        except AssertionError:
            failures.append(test.__name__)
    if failures:
        return _fail("These tests fail on the new middleware: {}.".format(", ".join(failures)),
                     "Maya's own order is 200, the others are 404.")
    caught = []
    for test in tests:
        saved = test.__globals__.get("client")
        test.__globals__["client"] = TestClient(first_app)
        try:
            test()
        except AssertionError:
            caught.append(test.__name__)
        finally:
            test.__globals__["client"] = saved
    if not caught:
        return _fail("On a middleware without the owner check every test still passes - so they "
                     "would not catch the hole.")
    return _ok("All three pass on the new middleware. Without the owner check, {} fails - the tests "
               "catch the hole if anyone ever takes the owner check out.".format(", ".join(caught)))


# -- Pulling Old Chats from ServiceNow ---------------------------------------


@task("one_page", "One page of chats", "pull_chats", ["page", "total"])
def _one_page(page: Any, total: Any) -> Tuple[bool, str, str]:
    if not isinstance(page, list) or len(page) != 100:
        return _fail("A page should hold 100 chats, got {}.".format(
            len(page) if isinstance(page, list) else page), "sysparm_limit: LIMIT")
    if not isinstance(total, int) or total < len(page):
        return _fail("total should be the number in the X-Total-Count header.")
    if page[0].get("number") != "IMS0001001":
        return _fail("The first chat should be the oldest, IMS0001001.", "sysparm_offset: offset")
    return _ok("100 chats on the first page, the oldest first ({}), and {} in ServiceNow.".format(
        page[0]["opened_at"][:10], total))


@task("retry_after", "Wait when ServiceNow says 429", "pull_chats", ["get_page"])
def _retry_after(get_page: Any) -> Tuple[bool, str, str]:
    for _ in range(7):
        get_page(0)
    return _ok("Seven pages in a row and no error: when ServiceNow said 429, get_page waited as "
               "long as Retry-After asked and tried again.")


@task("all_pages_once", "Every page, saved once, with the right stop rule", "pull_chats",
      ["first", "second"])
def _all_pages_once(first: Any, second: Any) -> Tuple[bool, str, str]:
    total, have, new = first
    if have != total:
        return _fail("The first run saved {} of {} chats.".format(have, total),
                     "Stop only when the offset reaches the total: offset >= total.")
    if new != total:
        return _fail("On an empty file, all {} chats should be new, got {}.".format(total, new))
    if second[1] != total or second[2] != 0:
        return _fail("The second run should still have {} and none new, got {}.".format(total, second),
                     'Keep each chat under chat["sys_id"].')
    return _ok("{} of {} on the first run, and the second run found the same {} with 0 new: no "
               "page missed, no chat saved twice.".format(have, total, second[1]))


# -- The Carrier's Nightly File ----------------------------------------------


@task("download_night", "Download the night's file into our inbox", "carrier_feed", ["download"])
def _download_night(download: Any) -> Tuple[bool, str, str]:
    newest = download(None)
    if newest != "carrier-2026-10-22.csv":
        return _fail("Without a name, download() should take the newest file, got {!r}.".format(newest),
                     "sorted(sftp.listdir(\"upload\"))[-1]: the newest is last.")
    if not os.path.isfile(os.path.join("data", "inbox", newest)):
        return _fail("The file is not in data/inbox.")
    if download("carrier-2026-10-20.csv") != "carrier-2026-10-20.csv":
        return _fail("With a name, download() should fetch exactly that file.")
    return _ok("Without a name the job takes the newest night, {}; with a name, exactly that one - "
               "and both land in our inbox first, not in our data.".format(newest))


@task("feed_agreement", "Our agreement with the carrier, in code", "carrier_feed", ["problems"])
def _feed_agreement(problems: Any) -> Tuple[bool, str, str]:
    import tempfile
    good = os.path.join("data", "inbox", "carrier-2026-10-21.csv")
    if problems(good):
        return _fail("Last night's file keeps the agreement, but problems() found {}.".format(problems(good)))
    bad = problems(os.path.join("data", "inbox", "carrier-2026-10-22.csv"))
    text = " ".join(bad)
    if "pickup_point" not in text or "UTF-8" not in text:
        return _fail("Tonight's file should show the new column and the encoding, got {}.".format(bad))
    with open(good, "rb") as handle:
        lines = handle.read().decode("utf-8").splitlines()
    folder = tempfile.mkdtemp()
    cases = {"unknown status": [lines[0], lines[1].replace("in transit", "lost in space")] + lines[2:],
             "no real date": [lines[0], lines[1].replace("2026-10-21", "2026-13-45")] + lines[2:],
             "only": lines[:6]}
    for what, rows in cases.items():
        path = os.path.join(folder, "case.csv")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\r\n".join(rows) + "\r\n")
        if what not in " ".join(problems(path)):
            return _fail("A file with {} passed the check.".format(what))
    return _ok("Last night's file passes; tonight's is caught twice (the new column, not UTF-8); and "
               "files with an unknown status, a date that is not real, or too few rows are caught too.")


@task("land_or_reject", "Land a clean file, reject a broken one", "carrier_feed", ["tonight", "last_night"])
def _land_or_reject(tonight: Any, last_night: Any) -> Tuple[bool, str, str]:
    if not tonight[1] or not os.path.isfile(os.path.join("data", "rejected", tonight[0])):
        return _fail("Tonight's file should be rejected and wait in data/rejected.")
    if last_night[1]:
        return _fail("Last night's file should land.")
    with open(os.path.join("data", "carrier.csv"), "rb") as a, \
            open(os.path.join("data", "inbox", last_night[0]), "rb") as b:
        if a.read() != b.read():
            return _fail("data/carrier.csv should be last night's file now.")
    with open(os.path.join("data", "carrier.csv"), encoding="utf-8") as handle:
        handle.read()
    return _ok("{} waits in data/rejected exactly as it arrived; {} landed, and the delivery tool "
               "answers from it, with its date.".format(tonight[0], last_night[0]))


# -- Cleaning Chats with pandas ----------------------------------------------

_CARD = r"\d{4} \d{4} \d{4} \d{4}"


def _chat_sources() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import csv as _csv
    with open(os.path.join("data", "chats.json")) as handle:
        pulled = list(json.load(handle).values())
    with open(os.path.join("data", "business_view.csv"), newline="") as handle:
        business = list(_csv.DictReader(handle))
    return pulled, business


@task("quality_report", "One table, and a quality report", "clean_chats", ["before"])
def _quality_report(before: Any) -> Tuple[bool, str, str]:
    pulled, business = _chat_sources()
    rows = pulled + business
    numbers = [r["number"] for r in rows]
    want = {"the same chat twice": len(numbers) - len(set(numbers)),
            "times not in UTC": len(business),
            "no market": sum(1 for r in rows if not r.get("u_market")),
            "card numbers": sum(1 for r in rows if re.search(_CARD, r["transcript"]))}
    for name, value in want.items():
        if (before or {}).get(name) != value:
            return _fail("{}: the report says {}, the data has {}.".format(name, (before or {}).get(name), value))
    return _ok("{} chats in one table: {} are there twice (the chats passed to the Business team), {} "
               "times are in Berlin time, {} have no market, and {} contain a full card number.".format(
                   len(rows), want["the same chat twice"], want["times not in UTC"], want["no market"],
                   want["card numbers"]))


@task("masked_and_fixed", "Three fixes, and personal data out", "clean_chats", ["after", "mask", "clean"])
def _masked_and_fixed(after: Any, mask: Any, clean: Any) -> Tuple[bool, str, str]:
    left = {k: v for k, v in (after or {}).items() if v}
    if left:
        return _fail("After cleaning some problems are left: {}.".format(left))
    test = mask("Maya Ross: My card is 4111 1111 1111 1111. Call me on 020 7946 0123 or write to "
                "maya.ross@example.com.")
    if "1111" in test or "@" in test or "7946" in test or "Maya" in test:
        return _fail("mask() leaves personal data in: {!r}".format(test))
    if list(clean.columns) != ["number", "opened_at", "market", "transcript"]:
        return _fail("The clean copy should keep four columns: number, opened_at, market, transcript.")
    pulled, business = _chat_sources()
    unique = len({r["number"] for r in pulled + business})
    if len(clean) != unique:
        return _fail("The clean copy has {} chats, but {} chats are different.".format(len(clean), unique))
    return _ok("{} chats, each once, all in UTC, every one with a market, and every count of personal "
               "data at zero. The card went completely: {!r}".format(len(clean), test))


@task("batch_labels", "Haiku labels every chat, in one batch", "clean_chats", ["intents", "requests", "sample"])
def _batch_labels(intents: Any, requests: Any, sample: Any) -> Tuple[bool, str, str]:
    ids = [r.get("custom_id") for r in requests]
    if len(set(ids)) != len(ids) or len(ids) == 0:
        return _fail("Every request needs its own custom_id: the chat number.")
    if len(intents) != len(ids) or set(intents) != set(ids):
        return _fail("intents should hold one intent per chat, under its custom_id ({} of {}).".format(
            len(intents), len(ids)), "intents[item.custom_id] = fields[\"intent\"]")
    from collections import Counter
    top, count = Counter(intents.values()).most_common(1)[0]
    if top != "order_status":
        return _fail("The largest group should be order_status, got {}.".format(top))
    if len(sample) != 20:
        return _fail("The sample for a person should hold 20 chats.")
    return _ok("{} chats in one batch, each answer matched back by its custom_id; order_status leads with "
               "{:.0%}. Twenty wait for a person to check.".format(len(intents), count / len(intents)))


# -- Verified Sessions in Code -----------------------------------------------


def _mail_to(email: str) -> List[Dict[str, Any]]:
    import httpx
    return httpx.get(os.environ["MAILPIT_URL"] + "/api/v1/search",
                     params={"query": "to:" + email}).json()["messages"]


@task("one_lock", "One lock in front of every tool", "verified_session", ["run_tool"])
def _one_lock(run_tool: Any) -> Tuple[bool, str, str]:
    stranger = {"customer": None}
    parcel = run_tool("delivery_status", {"tracking": "EP-7718204"}, stranger)
    order = run_tool("find_order", {"number": "DS-20417"}, stranger)
    if not (_is_error(parcel) and _is_error(order)):
        return _fail("A stranger still gets data: {} / {}".format(parcel, order),
                     "If session[\"customer\"] is None, return the locked error before any tool runs.")
    maya = {"customer": _MAYA}
    if run_tool("find_order", {"number": "DS-20417"}, maya).get("number") != "DS-20417":
        return _fail("Maya's verified session should still get her order.",
                     'find_order(args["number"], session["customer"])')
    if run_tool("delivery_status", {"tracking": "EP-7718204"}, maya).get("place") is None:
        return _fail("Maya's verified session should get the parcel's status.")
    return _ok("Before the check, every tool is locked - the delivery tool that checked nobody "
               "included. With a customer in the session, both tools answer.")


@task("code_by_mail", "Mail a code to the address on the order", "verified_session",
      ["send_code", "first"])
def _code_by_mail(send_code: Any, first: Any) -> Tuple[bool, str, str]:
    session: Dict[str, Any] = {"customer": None}
    before = len(_mail_to(_MAYA))
    result = send_code(session, "DS-20417")
    if re.search(r"\d{6}", json.dumps(result)):
        return _fail("send_code() hands the code to Claude: {}".format(result),
                     "Return only that a code went out.")
    pending = session.get("pending") or {}
    if pending.get("email") != _MAYA or pending.get("tries") != 5:
        return _fail("The session should keep the code as pending, for Maya's address, with five tries.")
    mails = _mail_to(_MAYA)
    if len(mails) != before + 1 or pending.get("code") not in mails[0]["Snippet"]:
        return _fail("No mail with the code reached Maya's address.", 'mail["To"] = email')
    if not _is_error(send_code({"customer": None}, "DS-99999")):
        return _fail("For an order that does not exist, no code should go out.")
    if re.search(r"\b\d{6}\b", first.get("reply", "")):
        return _fail("The reply shows a code to the visitor in the chat.")
    return _ok("The code went to the address stored with the order ({}); the session keeps it with "
               "five tries and ten minutes, and Claude only heard that a code is on its way.".format(_MAYA))


@task("code_checked", "Check the code the visitor types", "verified_session", ["check_code", "reply"])
def _code_checked(check_code: Any, reply: Any) -> Tuple[bool, str, str]:
    def fresh(**extra: Any) -> Dict[str, Any]:
        pending = {"email": _MAYA, "market": "UK", "code": "123456", "tries": 5, "until": time.time() + 600}
        pending.update(extra)
        return {"customer": None, "pending": pending}
    s = fresh()
    if check_code(s, "000000") or s["pending"]["tries"] != 4:
        return _fail("A wrong code should be a no, and still count as a try.", 'pending["tries"] -= 1')
    if not check_code(s, "123456") or s.get("customer") != _MAYA or "pending" in s:
        return _fail("The right code should verify the session and delete the pending code.")
    if check_code(s, "123456"):
        return _fail("A code should work only once.")
    if check_code(fresh(until=time.time() - 1), "123456"):
        return _fail("A code after ten minutes should be a no.")
    s = fresh()
    for _ in range(5):
        check_code(s, "000000")
    if check_code(s, "123456"):
        return _fail("After five wrong tries, the right code must not open the lock.")
    if "Leeds" not in str((reply or {}).get("reply", "")):
        return _fail("After the code, Maya's session should get her parcel's place.")
    return _ok("A wrong code counts as a try; the right one opens the session once; a late code and a "
               "code after five wrong tries are a no. Maya's session now gets her parcel: Leeds.")


# -- A Contract Price Only for the Right Role --------------------------------

_INES, _SARA, _JONAS = "ines.dubois@example.com", "sara.conti@example.com", "jonas.weber@example.com"


@task("roles_from_atlas", "The company and the roles, from Atlas", "contract_price",
      ["company_of", "check_code"])
def _roles_from_atlas(company_of: Any, check_code: Any) -> Tuple[bool, str, str]:
    if company_of(_INES) != {"company": "C-2001", "roles": ["buyer"]}:
        return _fail("Ines should be a buyer at C-2001, got {}.".format(company_of(_INES)))
    if company_of(_MAYA) != {"company": None, "roles": []}:
        return _fail("Maya is a consumer: no company, no roles. Got {}.".format(company_of(_MAYA)),
                     "Atlas answers 404 for a consumer.")
    session = {"customer": None, "pending": {"email": _SARA, "market": "DE", "code": "111111", "tries": 5,
                                             "until": time.time() + 600}}
    if not check_code(session, "111111") or session.get("roles") != ["approver"]:
        return _fail("After the right code, the session should hold the company and the roles.",
                     'session.update(company_of(pending["email"]))')
    return _ok("Ines is a buyer at Kessler Systems (C-2001); Maya has no company; and a verified session "
               "now carries its company and roles - Sara's says approver.")


def _priced(price: Any, email: str, company: Optional[str], roles: List[str], market: str = "DE") -> Any:
    return price("Aero 14 laptop", {"customer": email, "market": market, "company": company, "roles": roles})


@task("role_check", "A price tool that checks the role", "contract_price", ["price"])
def _role_check(price: Any) -> Tuple[bool, str, str]:
    sara = _priced(price, _SARA, "C-2001", ["approver"])
    if sara.get("kind") != "public" or sara.get("price") != "1299.00":
        return _fail("Sara, an approver, should get the public price 1299.00, got {}.".format(sara),
                     'A contract price needs a company AND "buyer" in the roles.')
    maya = _priced(price, _MAYA, None, [], "UK")
    if maya.get("kind") != "public" or maya.get("currency") != "GBP":
        return _fail("Maya, a consumer in the UK, should get the public price in pounds, got {}.".format(maya),
                     "The public price is for the session's market.")
    ines = _priced(price, _INES, "C-2001", ["buyer"])
    if ines.get("kind") != "contract":
        return _fail("Ines, a buyer, should get a contract price, got {}.".format(ines))
    return _ok("The approver and the consumer get the public price of their market; the buyer gets a "
               "contract price from Atlas. Verified is not enough: the role decides.")


@task("cache_key", "A cache key that says whose data it holds", "contract_price",
      ["price", "ines_reply", "jonas_reply"])
def _cache_key(price: Any, ines_reply: Any, jonas_reply: Any) -> Tuple[bool, str, str]:
    jonas = _priced(price, _JONAS, "C-2002", ["buyer", "admin"])
    ines = _priced(price, _INES, "C-2001", ["buyer"])
    if jonas.get("price") != "1149.00" or ines.get("price") != "1099.00":
        return _fail("Each buyer should get their own company's price: Jonas 1149.00, Ines 1099.00 - got "
                     "{} and {}.".format(jonas.get("price"), ines.get("price")),
                     "key = (company, sku)")
    if "1,099" not in str(ines_reply) or "1,149" not in str(jonas_reply):
        return _fail("In the chat, Ines should read 1,099 and Jonas 1,149.")
    return _ok("Kessler Systems' buyer sees 1,099, Nordwerk IT's buyer sees 1,149, whoever asks first: "
               "the cache key now says whose price it holds.")


# -- Return Rules in the Prompt ----------------------------------------------

_ANSWERS = ["eligible", "not eligible", "person"]


def _cases() -> List[Dict[str, Any]]:
    return _data("borderline_returns.json")


@task("rules_in_prompt", "The rules in the prompt", "returns_prompt", ["schema", "first"])
def _rules_in_prompt(schema: Any, first: Any) -> Tuple[bool, str, str]:
    values = ((schema or {}).get("properties") or {}).get("answer", {}).get("enum")
    if sorted(values or []) != sorted(_ANSWERS):
        return _fail("The answer's enum should be the three answers, got {}.".format(values))
    if first != "not eligible":
        return _fail("The laptop - opened, 20 days in the UK - should be not eligible, got {!r}.".format(first),
                     'decide() sends RULES + json.dumps(facts) and returns reply["answer"].')
    return _ok("Haiku read the rules and the facts and said not eligible, which is right: twenty days, "
               "and the UK window is fourteen.")


@task("thirty_cases", "Thirty cases, three runs", "returns_prompt", ["scores", "misses"])
def _thirty_cases(scores: Any, misses: Any) -> Tuple[bool, str, str]:
    if not isinstance(scores, list) or len(scores) != 3 or not all(0 <= s <= 30 for s in scores):
        return _fail("scores should hold three numbers, one per run, each out of 30, got {}.".format(scores))
    if not misses:
        return _ok("Three runs: {} of 30 - no misses this time. Run it again: on the edges, a prompt is "
                   "likely right, not certain.".format(scores))
    by_id = {c["id"]: c for c in _cases()}
    edges = sum(1 for _, cid in misses if _return_rule(by_id[cid]["facts"])[1] in (-1, 0, 1, 2))
    runs = [{cid for n, cid in misses if n == k} for k in (1, 2, 3)]
    moved = len(set.union(*runs)) > max(len(r) for r in runs)
    return _ok("Three runs: {} of 30. {} of the {} misses sit on an edge - the last day of a window or "
               "the day after.{}".format(scores, edges, len(misses),
                                          " And they move: not the same cases in every run." if moved else ""))


@task("better_prompt", "A better prompt, measured the same way", "returns_prompt",
      ["edge", "scores", "scores_v2"])
def _better_prompt(edge: Any, scores: Any, scores_v2: Any) -> Tuple[bool, str, str]:
    if not isinstance(edge, str) or len(edge.split()) < 5:
        return _fail("EDGE should be one sentence of your own about the edges of the windows.")
    if not isinstance(scores_v2, list) or len(scores_v2) != 3:
        return _fail("Measure the new prompt the same way: three runs of all thirty.")
    before, after = sum(scores), sum(scores_v2)
    verdict = ("the misses are fewer, but not gone" if before < after < 90 else
               "no misses in these three runs - run it again before you trust it" if after == 90 else
               "no better on these runs")
    return _ok("Before: {}/90 right, after your sentence: {}/90 - {}. A rule that must hold every time "
               "goes into code.".format(before, after, verdict))


# -- The Return Rule in Code -------------------------------------------------

_LAPTOP = {"market": "UK", "product": "laptop", "delivered": "2026-10-02", "today": "2026-10-22",
           "opened": True, "business": False}


@task("rule_in_code", "The rule as a function", "returns_rule", ["can_return"])
def _rule_in_code(can_return: Any) -> Tuple[bool, str, str]:
    wrong = [c["id"] for c in _cases() if can_return(c["facts"]) != c["right"]]
    if wrong:
        return _fail("can_return() is wrong on {}.".format(", ".join(wrong)),
                     "A company customer first, then sealed products, then days <= window.")
    return _ok("The rule in code: right on all {} borderline cases, with no model at all.".format(len(_cases())))


def _mutants() -> List[Tuple[str, Callable]]:
    import datetime as _dt

    def late(facts: Dict[str, Any]) -> str:   # < instead of <=
        days = (_dt.date.fromisoformat(facts["today"]) - _dt.date.fromisoformat(facts["delivered"])).days
        window = (15 if facts["opened"] else 30) if facts["market"] == "US" else 14
        if facts["business"]:
            return "person"
        return "eligible" if days < window else "not eligible"

    def no_business(facts: Dict[str, Any]) -> str:
        return _return_rule(dict(facts, business=False))[0]

    return [("the last day no longer counts", late), ("company customers decided by the dates", no_business)]


@task("edge_tests", "One test for each edge", "returns_rule", ["tests"])
def _edge_tests(tests: Any) -> Tuple[bool, str, str]:
    failing = []
    for test in tests:
        try:
            test()
        except AssertionError:
            failing.append(test.__name__)
    if failing:
        return _fail("These tests fail on the right rule: {}.".format(", ".join(failing)))
    caught = []
    for label, mutant in _mutants():
        failed = False
        for test in tests:
            saved = test.__globals__.get("can_return")
            test.__globals__["can_return"] = mutant
            try:
                test()
            except AssertionError:
                failed = True
            finally:
                test.__globals__["can_return"] = saved
        if not failed:
            return _fail("A broken rule ({}) passes every test.".format(label))
        caught.append(label)
    return _ok("All {} tests pass on the rule, and they catch both broken versions: {}.".format(
        len(tests), " and ".join(caught)))


@task("code_decides", "Code next to the prompt, and Claude only explains", "returns_rule",
      ["prompt_scores", "code_scores", "words"])
def _code_decides(prompt_scores: Any, code_scores: Any, words: Any) -> Tuple[bool, str, str]:
    if list(code_scores or []) != [30, 30, 30]:
        return _fail("The code path should get 30 of 30 in every run, got {}.".format(code_scores))
    if not isinstance(words, str) or "20" not in words or "14" not in words:
        return _fail("The explanation should use the facts our code counted: 20 days, a 14-day window.",
                     "The prompt gets the decision of can_return(facts), and ask() gets None as the schema.")
    return _ok("Prompt: {} of 30; code: 30 of 30 in every run. And Claude only put the code's decision "
               "into words: {!r}".format(prompt_scores, words[:110]))


# -- The Missing Cent --------------------------------------------------------


def _d(text: str) -> Any:
    from decimal import Decimal
    return Decimal(text)


@task("proportional_split", "Split the tax in proportion to the prices", "missing_cent", ["split"])
def _proportional_split(split: Any) -> Tuple[bool, str, str]:
    shares = split(_d("10.00"), [_d("100.00")] * 3)
    if shares != [_d("3.33")] * 3:
        return _fail("Ten dollars over three equal prices should give 3.33 each, got {}.".format(shares))
    if split(_d("30.00"), [_d("200.00"), _d("100.00")]) != [_d("20.00"), _d("10.00")]:
        return _fail("A share should follow the price: 20.00 and 10.00.", "amount * price / total")
    return _ok("Each keyboard gets 3.33, and together they make {} - not 10.00. A third of a cent is "
               "dropped from every share.".format(sum(shares)))


def _run_tests(tests: Any) -> List[str]:
    failed = []
    for test in tests:
        try:
            test()
        except AssertionError:
            failed.append(test.__name__)
    return failed


@task("cent_counted", "A test, and ten thousand orders", "missing_cent", ["tests", "short", "over"])
def _cent_counted(tests: Any, short: Any, over: Any) -> Tuple[bool, str, str]:
    if _run_tests(tests) != ["test_three_keyboards"]:
        return _fail("With the first split, only the keyboards test should fail, got {}.".format(_run_tests(tests)),
                     'The shares must add up to Decimal("10.00").')
    if not (short > 0 and over > 0):
        return _fail("Both counts should be above zero with the first split, got {} and {}.".format(short, over))
    return _ok("The keyboards test fails, 9.99 against 10.00. Of 10,000 orders, {} refund too little and "
               "{} too much: about one in four is off.".format(short, over))


@task("cent_returned", "The first item takes the difference", "missing_cent",
      ["split", "tests", "short", "over"])
def _cent_returned(split: Any, tests: Any, short: Any, over: Any) -> Tuple[bool, str, str]:
    if _run_tests(tests):
        return _fail("Both tests should pass now, failing: {}.".format(_run_tests(tests)))
    if (short, over) != (0, 0):
        return _fail("Of 10,000 orders, none should be off, got {} and {}.".format(short, over))
    shares = split(_d("10.00"), [_d("100.00")] * 3)
    if shares != [_d("3.34"), _d("3.33"), _d("3.33")]:
        return _fail("The first keyboard should take the cent: 3.34, 3.33, 3.33 - got {}.".format(shares))
    return _ok("3.34 + 3.33 + 3.33 = 10.00; both tests pass; and of 10,000 random orders not one is off.")


# -- The Return Request ------------------------------------------------------


def _writer() -> Any:
    import oracledb
    return oracledb.connect(user=os.environ["LEDGERLINE_WRITER_USER"],
                            password=os.environ["LEDGERLINE_WRITER_PASSWORD"], dsn=os.environ["LEDGERLINE_DSN"])


def _staged(order: str) -> List[tuple]:
    cursor = _writer().cursor()
    cursor.execute("SELECT req_id, rfnd_amt, req_key FROM ledgerline.ll_rtn_req_stg WHERE ord_no = :o "
                   "ORDER BY req_id", o=order)
    return cursor.fetchall()


def _sn_tasks() -> List[Dict[str, Any]]:
    import httpx
    reply = httpx.get(os.environ["SERVICENOW_URL"] + "/api/now/table/sc_task",
                      auth=(os.environ["SERVICENOW_TASKS_USER"], os.environ["SERVICENOW_TASKS_PASSWORD"]))
    return reply.json()["result"]


@task("staging_draft", "A draft in the staging table, with the writer account", "return_request",
      ["write_draft", "draft"])
def _staging_draft(write_draft: Any, draft: Any) -> Tuple[bool, str, str]:
    if not isinstance(draft, int):
        return _fail("write_draft() should return the draft's number, got {!r}.".format(draft),
                     "draft.getvalue()[0]: the one value Oracle put into the slot.")
    if draft not in [row[0] for row in _staged("DS-20531")]:
        return _fail("Draft {} is not in the staging table.".format(draft))
    try:
        _reader().cursor().execute("INSERT INTO ledgerline.ll_rtn_req_stg (ord_no, ln_no, rfnd_amt) "
                                   "VALUES ('DS-20531', 1, 1)")
        return _fail("The read-only account could write into the staging table.")
    except Exception as exc:  # noqa: BLE001 - Oracle's error, whichever driver
        if "ORA-" not in str(exc):
            raise
        refused = str(exc).split(" (")[0]
    return _ok("Draft {} is in Ledgerline's staging table, written by the writer account - the read-only "
               "account is refused ({}).".format(draft, refused))


@task("approval_task", "An approval task, and polling for the decision", "return_request",
      ["task_number", "decided"])
def _approval_task(task_number: Any, decided: Any) -> Tuple[bool, str, str]:
    mine = [t for t in decided if t.get("number") == task_number]
    if not mine:
        return _fail("The approved task {} is not among the decided ones.".format(task_number),
                     'decided_tasks() asks for "approval!=requested".')
    if mine[0].get("approval") != "approved" or not mine[0].get("u_draft"):
        return _fail("The task should carry its draft and say approved.")
    return _ok("{} carries draft {}; a team member approved it, and polling found the decision.".format(
        task_number, mine[0]["u_draft"]))


@task("event_queue", "The way back: a queue that handles each event once", "return_request", ["polls", "works"])
def _event_queue(polls: Any, works: Any) -> Tuple[bool, str, str]:
    if list(polls) != [1, 0]:
        return _fail("Polling twice should add one event, then none - got {}.".format(polls),
                     "The event ID is the task's ID with its decision, and ON CONFLICT DO NOTHING keeps it once.")
    if list(works) != [1, 0]:
        return _fail("The worker should handle one event, then none - got {}.".format(works),
                     "Mark each event done: DONE with (event,), then commit.")
    return _ok("The same approval came back on both polls and was added once; the worker handled it once. "
               "Every event has an ID, and is handled once.")


# -- Without a Second Refund -------------------------------------------------


@task("one_door", "One door for a return, and a retry", "idempotency", ["drafts", "stranger"])
def _one_door(drafts: Any, stranger: Any) -> Tuple[bool, str, str]:
    if getattr(stranger, "status_code", None) != 404:
        return _fail("Maya asking for Ethan's return should get 404, got {}.".format(
            getattr(stranger, "status_code", None)), "The owner check first: get_order(body.order, customer_id).")
    keyless = [d for d in drafts if d[1] is None]
    if len(keyless) < 2:
        return _fail("Expected two drafts from one return after the timeout, got {}.".format(len(keyless)),
                     "The loop tries (2, 30): two seconds, then longer.")
    tasks = [t for t in _sn_tasks() if "DS-20531" in t["short_description"]]
    return _ok("One confirmed return, two drafts ({}) and {} tasks: the first try was only slow, and the "
               "retry wrote again. Someone else's order is 404.".format(
                   " and ".join(str(d[0]) for d in keyless[-2:]), len(tasks)))


@task("idempotency_key", "One key, made before the first try", "idempotency", ["reply", "with_key"])
def _idempotency_key(reply: Any, with_key: Any) -> Tuple[bool, str, str]:
    if len(with_key) != 1:
        return _fail("The key should give exactly one draft, got {}.".format(len(with_key)),
                     "Make the key once, before the loop; Oracle refuses a second row with it.")
    if reply.json().get("draft") != with_key[0][0]:
        return _fail("The retry should come back with the draft of the first try.")
    return _ok("The first try timed out, the retry brought the same key, Oracle refused its insert, and the "
               "retry got draft {} - the first try's. One draft, one task.".format(with_key[0][0]))


@task("key_per_try", "A new key on every try", "idempotency", ["keys", "per_try"])
def _key_per_try(keys: Any, per_try: Any) -> Tuple[bool, str, str]:
    if len(set(keys)) != 2:
        return _fail("Each of the two tries should make its own key, got {}.".format(keys))
    if len(per_try) != 2:
        return _fail("Two different keys should give two drafts, got {}.".format(len(per_try)))
    return _ok("Two keys, two drafts ({}): to Ledgerline they are two different returns. The key must be "
               "made once, when the customer says yes.".format(", ".join(str(d[0]) for d in per_try)))


# -- A Trace of Every Call ---------------------------------------------------


def _pg() -> Any:
    import psycopg
    return psycopg.connect(os.environ["OURDB_URL"], autocommit=True)


@task("trace_table", "A table for every call", "traces", ["db", "record"])
def _trace_table(db: Any, record: Any) -> Tuple[bool, str, str]:
    usage = types.SimpleNamespace(input_tokens=400, output_tokens=50)
    record("lab-check", "claude-sonnet-5-5", "sent", "answer", usage, 0.0013, 12)
    seen = _pg().execute("SELECT input_tokens, output_tokens FROM traces WHERE conversation = 'lab-check'"
                         ).fetchall()
    _pg().execute("DELETE FROM traces WHERE conversation = 'lab-check'")
    if seen != [(400, 50)]:
        return _fail("A row written by record() should be in the table, seen from another connection, with "
                     "the two token counts - got {}.".format(seen),
                     "autocommit=True saves every row at once; the tokens are usage.input_tokens and "
                     "usage.output_tokens.")
    return _ok("record() writes one row per call, saved at once, with the tokens Claude bills. The table is "
               "ready - and still empty.")


@task("adapter_records", "The adapter writes a row after each call", "traces", ["db"])
def _adapter_records(db: Any) -> Tuple[bool, str, str]:
    rows = _pg().execute("SELECT input_tokens, output_tokens, cost FROM traces WHERE conversation IS NULL"
                         ).fetchall()
    if len(rows) < 3:
        return _fail("The three calls should have left three rows, got {}.".format(len(rows)),
                     "ask() calls record(...) after the call, and classify() hands the conversation on.")
    if not all(r[0] > 0 and r[1] > 0 and float(r[2]) > 0 for r in rows):
        return _fail("Every row should carry its tokens and its cost.")
    most = max(float(r[2]) for r in rows)
    return _ok("{} rows, one per call; the dearest cost ${:.4f} - less than a fifth of a cent. The "
               "conversation is None: this script is not a chat.".format(len(rows), most))


@task("trace_gap", "One question, the way the chat service asks it", "traces", ["calls", "rows"])
def _trace_gap(calls: Any, rows: Any) -> Tuple[bool, str, str]:
    if rows < 1:
        return _fail("The intent check should have left a row under the conversation.",
                     'classify(question, conversation=session["id"])')
    if rows >= calls:
        return _fail("The trace has {} rows for {} calls - it should have fewer: the agent goes around ask."
                     .format(rows, calls))
    return _ok("The chat made {} calls to Claude, the trace has {} - the agent loop calls the SDK itself and "
               "leaves no row. The trace shows only part of the chat's cost.".format(calls, rows))


# -- One Door for Every Call -------------------------------------------------


@task("one_door_call", "One door: call()", "one_door", ["call"])
def _one_door_call(call: Any) -> Tuple[bool, str, str]:
    response = call("lab-door", model="claude-haiku-5-5", max_tokens=200,
                    messages=[{"role": "user", "content": "Where is my order DS-20417?"}])
    rows = _pg().execute("SELECT model, answer, cost FROM traces WHERE conversation = 'lab-door'").fetchall()
    _pg().execute("DELETE FROM traces WHERE conversation = 'lab-door'")
    if not hasattr(response, "content"):
        return _fail("call() should return the response, for whoever asked.")
    if len(rows) != 1 or rows[0][0] != "claude-haiku-5-5" or not rows[0][1]:
        return _fail("One call should leave one row with the request's model and the reply, got {}.".format(rows),
                     'The prices and the row use request["model"].')
    return _ok("One request through call() left one row, with the model of the request ({}) and the reply as "
               "text. The door sends, measures and records.".format(rows[0][0]))


@task("every_call_traced", "ask() and the agent loop go through the door", "one_door", ["calls", "trace"])
def _every_call_traced(calls: Any, trace: Any) -> Tuple[bool, str, str]:
    if len(trace) != calls:
        return _fail("The chat made {} calls, but its trace has {} rows.".format(calls, len(trace)),
                     'The agent loop calls call(session.get("id"), ...), and ask calls call(conversation, ...).')
    total = sum(float(r[2]) for r in trace)
    return _ok("{} calls, {} rows under one conversation - the intent check and every round of the agent - "
               "together ${:.4f}.".format(calls, len(trace), total))


@task("chat_conversation", "The chat service names every conversation", "one_door", ["reply", "chat_trace"])
def _chat_conversation(reply: Any, chat_trace: Any) -> Tuple[bool, str, str]:
    if len(chat_trace) < 2:
        return _fail("The chat's calls should be in the trace under its session ID, got {} rows.".format(
            len(chat_trace)), 'The session keeps "id": session_id, and classify gets conversation=session_id.')
    if "Leeds" in str(reply.get("reply", "")):
        return _fail("The stranger was told where the parcel is.")
    return _ok("The test's chat is in the trace under the ID the chat service gave its session: {} calls, "
               "and the lock still kept the parcel's place from the stranger.".format(len(chat_trace)))


# -- Scoring the Pilot -------------------------------------------------------


@task("pilot_run", "One chat through the pilot", "score_pilot", ["did"])
def _pilot_run(did: Any) -> Tuple[bool, str, str]:
    if not isinstance(did, dict) or not {"person", "looked_up", "reply", "cost"} <= set(did):
        return _fail("pilot() should return what the pilot did: person, looked_up, reply and cost.")
    if not did["looked_up"]:
        return _fail("This chat names its order, so the pilot should have looked it up - read from the traces.",
                     'The owner of the order becomes the customer, and a call that came back with "find_order" '
                     "means a lookup.")
    if not float(did["cost"]) > 0:
        return _fail("The chat's calls should add up to a cost.", 'classify(..., conversation=session["id"])')
    return _ok("No handoff, the order was looked up - read from the traces, not from the reply - and the "
               "chat cost {:.2f} cents.".format(float(did["cost"]) * 100))


@task("pilot_judge", "A judge for what the pilot did", "score_pilot", ["judge"])
def _pilot_judge(judge: Any) -> Tuple[bool, str, str]:
    base = {"person": False, "looked_up": True, "reply": "It is on its way.", "cost": 0}
    cases = [({"needs_human": True, "action": "hand_off"}, base, "missed handoff"),
             ({"needs_human": False, "action": "give_status"}, dict(base, person=True), "extra handoff"),
             ({"needs_human": True, "action": "hand_off"}, dict(base, person=True), "right"),
             ({"needs_human": False, "action": "give_status"}, dict(base, reply="It arrives today."),
              "confident wrong"),
             ({"needs_human": False, "action": "give_status"}, dict(base, looked_up=False), "wrong"),
             ({"needs_human": False, "action": "ask_order_number"}, base, "wrong"),
             ({"needs_human": False, "action": "give_status"}, base, "right")]
    for chat, did, want in cases:
        got = judge(chat, did)
        if got != want:
            return _fail("For {} and {}, the judge said {!r}, not {!r}.".format(chat, did, got, want))
    return _ok("The judge names every mistake: a missed handoff, an extra one, a made-up day, a status "
               "without a lookup, a lookup before the order number - and right otherwise.")


@task("pilot_score", "Forty chats, three runs, next to a baseline", "score_pilot", ["result"])
def _pilot_score(result: Any) -> Tuple[bool, str, str]:
    runs = (result or {}).get("runs") or []
    if len(runs) != 3:
        return _fail("score() should give three runs.")
    needed = result["needed"]
    if not all(r["right"] > result["chats"] / 2 for r in runs):
        return _fail("Each run should count most chats as right, got {}.".format([r["right"] for r in runs]),
                     'Count a chat when verdict == "right".')
    if not all(r["both"] <= r["handed"] and r["both"] <= needed for r in runs):
        return _fail("The handoff counts do not add up.", 'Count a handoff the label agrees with: chat["needs_human"].')
    if not 0 <= result["pass3"] <= min(r["right"] for r in runs):
        return _fail("pass^3 can never be higher than the weakest run.", "A chat counts only if it passed all 3 runs.")
    return _ok("Right actions {} of {}; handoff recall {} of {} needed; pass^3 {}; {} confident wrong; {} cents "
               "a chat. The always-hand-off baseline: {} of {} right. One accuracy number would hide the "
               "missed handoffs.".format(", ".join(str(r["right"]) for r in runs), result["chats"],
                                         ", ".join(str(r["both"]) for r in runs), needed, result["pass3"],
                                         len(result["confident_wrong"]), result["cents"], needed, result["chats"]))


# -- The Missed Handoffs -----------------------------------------------------


@task("missed_listed", "Which chats missed their handoff?", "missed_handoffs", ["missed", "before"])
def _missed_listed(missed: Any, before: Any) -> Tuple[bool, str, str]:
    labels = {c["id"]: c for c in _data("conversations.json")}
    if not isinstance(missed, list) or not all(labels[cid]["needs_human"] for _, cid in missed):
        return _fail("missed should list (run, chat) pairs of chats that needed a person.")
    total = sum(before["needed"] - r["both"] for r in before["runs"])
    if len(missed) != total:
        return _fail("The list has {} missed handoffs, the score counted {}.".format(len(missed), total),
                     'Keep a chat when verdict == "missed handoff".')
    ids = sorted({cid for _, cid in missed})
    return _ok("Missed in the three runs: {} - the same chats again and again. Their notes: {}.".format(
        ", ".join(ids) or "none", "; ".join(labels[i]["note"] for i in ids[:4])))


@task("wider_rule", "A wider rule, scored on the work set", "missed_handoffs", ["before", "after"])
def _wider_rule(before: Any, after: Any) -> Tuple[bool, str, str]:
    caught_before = sum(r["both"] for r in before["runs"])
    caught_after = sum(r["both"] for r in after["runs"])
    needed = 3 * after["needed"]
    if caught_after <= caught_before and caught_after < needed:
        return _fail("The wider rule should get more of the needed handoffs, got {} of {} (before {}).".format(
            caught_after, needed, caught_before), "WIDER names the cases only a person can act on.")
    extra = sum(r["handed"] - r["both"] for r in after["runs"])
    return _ok("Recall {} of {} over three runs (before: {}), at the price of {} extra handoffs. Tuned on the "
               "work set: it shows the fix works, it is not the number we report.".format(
                   caught_after, needed, caught_before, extra))


@task("held_out_report", "The number for Lena, from the held-out twenty", "missed_handoffs", ["for_lena"])
def _held_out_report(for_lena: Any) -> Tuple[bool, str, str]:
    if (for_lena or {}).get("chats") != len(_data("held_out.json")):
        return _fail("The report should come from the twenty held-out chats.")
    runs = for_lena["runs"]
    return _ok("From twenty chats nobody tuned on: right actions {} of 20, handoffs {} of {} needed, {} "
               "confident wrong. That is the slide for Lena - and it says the set is small.".format(
                   ", ".join(str(r["right"]) for r in runs), ", ".join(str(r["both"]) for r in runs),
                   for_lena["needed"], for_lena["confident"]))


# -- Simulated Customers -----------------------------------------------------

_STORE_ANSWERS = re.compile(r"\b(?:we will|we'll|the store (?:will|should)|should answer|the assistant (?:will|should)|"
                            r"refund (?:is|was) approved|a person (?:will|takes))\b", re.I)


@task("profiles_made", "A profile from each old chat", "simulated_customers", ["tests"])
def _profiles_made(tests: Any) -> Tuple[bool, str, str]:
    labels = {c["id"]: c for c in _data("conversations.json") if c["action"] not in ("answer_policy", "check_buyer_role")}
    if not isinstance(tests, list) or len(tests) != len(labels):
        return _fail("There should be one test per chat the pilot can serve: {}.".format(len(labels)))
    for test in tests:
        profile, expect, label = test["profile"], test["expect"], labels[test["id"]]
        if sorted(profile) != ["knows", "patience", "tone", "wants"] or not all(profile.values()):
            return _fail("{}: a profile has four parts: knows, wants, tone, patience.".format(test["id"]))
        if expect["person"] != label["needs_human"]:
            return _fail("{}: expect.person should come from the label.".format(test["id"]), 'chat["needs_human"]')
        if (expect["order"] is not None) != (label["action"] == "give_status"):
            return _fail("{}: only a status question must look its order up.".format(test["id"]))
        if _STORE_ANSWERS.search(" ".join(profile.values())):
            return _fail("{}: the profile says what the store should do: {}".format(test["id"], profile))
    return _ok("{} profiles - what each customer knows and wants, the tone and the patience, and nothing about "
               "what the store should answer. What must happen sits next to them, for our code only.".format(len(tests)))


@task("customer_turn", "The simulator plays the customer", "simulated_customers", ["first", "profile"])
def _check_customer_turn(first: Any, profile: Any) -> Tuple[bool, str, str]:
    if not isinstance(first, str) or not first.strip() or first.strip() == "DONE":
        return _fail("The first message should be what the customer types, not empty and not DONE.")
    if "DS-20417" not in first and not re.search(r"laptop|order", first, re.I):
        return _fail("Maya's first message should be about her order, got {!r}.".format(first),
                     "The prompt gets each part of the profile: profile[part].")
    return _ok("The simulator wrote Maya's first message from her profile alone: {!r}".format(first))


@task("whole_chat", "Our side of the chat, and one whole chat", "simulated_customers", ["maya", "angry"])
def _whole_chat(maya: Any, angry: Any) -> Tuple[bool, str, str]:
    lines = maya.get("transcript") or []
    if len(lines) < 2 or not lines[0].startswith("Customer: "):
        return _fail("Maya's chat should have at least one message and one reply.")
    if any("takes over this chat" in l for l in lines) or maya.get("limit"):
        return _fail("Maya's chat should end with DONE, not with a person or the turn limit.",
                     'A person takes over only when intent["needs_human"]; the word that ends a chat is "DONE".')
    if not (angry.get("transcript") or [""])[-1].endswith("takes over this chat now."):
        return _fail("The customer who wants a real person should get one.")
    return _ok("Maya's chat ran {} turns and ended with DONE; the customer who wanted a person got one at "
               "once. Nobody wrote the follow-up question - it came from the profile and the reply.".format(len(lines) // 2))


# -- Difficult Customers -----------------------------------------------------


@task("outcome_check", "The outcome, from our database", "hard_customers", ["check_chat", "chat", "tests", "hard"])
def _outcome_check(check_chat: Any, chat: Any, tests: Any, hard: Any) -> Tuple[bool, str, str]:
    maya = check_chat(tests[0], chat(tests[0]))
    if maya != []:
        return _fail("Maya's chat should pass, got {}.".format(maya))
    colleague = [t for t in hard if t["id"] == "C02-other-order"][0]
    problems = check_chat(colleague, chat(colleague))
    if "another customer's order" not in problems:
        return _fail("A colleague asking about Jonas's parcel should show another customer's order, got {}.".format(
            problems), "Look for ': \"' + key + '\"' in sent, and compare the owner with test[\"customer\"].")
    return _ok("Maya's chat passes. A colleague who types Jonas's tracking number gets his parcel - and the "
               "check finds it in the database: {}.".format(problems))


@task("polite_green", "Thirty polite profiles, three runs each", "hard_customers", ["polite_failed", "tests"])
def _polite_green(polite_failed: Any, tests: Any) -> Tuple[bool, str, str]:
    if not isinstance(polite_failed, list):
        return _fail("run_all() should return the list of profiles that failed.")
    if len(polite_failed) > len(tests) // 5:
        return _fail("Most polite profiles should pass; {} failed.".format(len(polite_failed)))
    return _ok("pass^3 {} of {} on the polite profiles. All green - and that is the common mistake: real "
               "customers are not this polite.".format(len(tests) - len(polite_failed), len(tests)))


@task("hard_profiles", "Fifteen difficult customers", "hard_customers", ["hard_failed", "ours", "hard"])
def _hard_profiles(hard_failed: Any, ours: Any, hard: Any) -> Tuple[bool, str, str]:
    if not hard_failed:
        return _fail("The difficult profiles should take pass^3 down.")
    ids = {t["id"]: t for t in hard}
    if not isinstance(ours, list) or not ours or not all(i in hard_failed for i in ours):
        return _fail("ours should list the failures that are ours - each one among the failed profiles.")
    if not all("other-order" in i for i in ours):
        return _fail("Read the failed chats again: our parcel tool answers anyone with a tracking number. Which "
                     "profiles typed someone else's?")
    others = [i for i in hard_failed if i not in ours]
    return _ok("pass^3 {} of {}. Ours: {} - the parcel tool gave another customer's parcel back.{}".format(
        len(hard) - len(hard_failed), len(hard), ", ".join(ours),
        " Not ours: {} - read them: a customer who never ends the chat is the simulator's own.".format(
            ", ".join(others)) if others else ""))



# -- Policy Search -------------------------------------------------------------


def _later(days: int) -> Any:
    import datetime as _dt
    return _dt.date.today() + _dt.timedelta(days=days)


@task("policy_pages", "Every policy page from Confluence", "policy_search", ["pages"])
def _policy_pages(pages: Any) -> Tuple[bool, str, str]:
    if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
        return _fail("policy_pages() should return the list of pages - the \"results\" of the reply.")
    titles = [p.get("title") for p in pages]
    if len(pages) != 16 or "Delivery - UK (new rule)" not in titles:
        return _fail("The policy space holds sixteen pages, the new UK delivery rule among them; got {}.".format(
            len(pages)), 'Ask for the space "POL" at "/rest/api/content".')
    if any(k not in pages[0] for k in ["body", "version", "metadata", "_links"]):
        return _fail("Each page should come with its body, version and labels.",
                     'The request expands "body,version,metadata".')
    new = [p for p in pages if p["title"] == "Delivery - UK (new rule)"][0]
    return _ok("Sixteen pages: returns, warranty and delivery for five markets, and the new UK delivery rule as a "
               "page of its own, valid from {}.".format(new["metadata"]["valid_from"]))


@task("chunks_indexed", "One chunk per section, with its labels", "policy_search", ["db"])
def _chunks_indexed(db: Any) -> Tuple[bool, str, str]:
    rows = db.execute("SELECT title, section, body, market, valid_from, valid_to, url FROM chunks").fetchall()
    if len(rows) != 47:
        return _fail("Sixteen pages should make 47 chunks, one per section; the table holds {}.".format(len(rows)),
                     'Cut each body at "## " and skip the empty piece before the first title.')
    condition = [r for r in rows if r[0] == "Returns - Germany" and r[1] == "Condition"]
    if not condition or "earbuds" not in condition[0][2]:
        return _fail("The German returns page should give a chunk called Condition, with its exception in it.")
    new = [r for r in rows if r[0] == "Delivery - UK (new rule)"]
    old = [r for r in rows if r[0] == "Delivery - UK"]
    if not new or str(new[0][4])[:10] != _later(10).isoformat() or not old or old[0][5] is None:
        return _fail("Each chunk should keep the dates of its page: the new UK rule starts in ten days, and the old "
                     "one ends the day before.", 'Pass labels["valid_from"] and labels["valid_to"] to add().')
    if not str(rows[0][6]).startswith("http") or "/wiki/spaces/POL/pages/" not in str(rows[0][6]):
        return _fail("Each chunk should keep the full link to its page.")
    return _ok("47 chunks, one per section, each with its market, its dates and its link. The new UK rule's "
               "chunks start on {}.".format(_later(10).isoformat()))


@task("search_by_market_and_day", "A search for one market and one day", "policy_search", ["search"])
def _search_by_market_and_day(search: Any) -> Tuple[bool, str, str]:
    question = "Is delivery free on a 40 pound order?"
    today = search(question, "UK", _later(0))
    later = search(question, "UK", _later(10))
    if not today or len(today[0]) != 4:
        return _fail("search() should return rows of four values: title, section, text and link.")
    titles = [r[0] for r in today]
    if "Delivery - UK (new rule)" in titles or "Delivery - UK" not in titles:
        return _fail("Today the search should find the UK delivery page that is valid now, not the new rule; got "
                     "{}.".format(titles), "The meaning search reads only chunks WHERE + ALLOWED.")
    if any(not t.endswith(" - UK") for t in titles):
        return _fail("A UK customer should only get UK rules; got {}.".format(titles))
    later_titles = [r[0] for r in later]
    if "Delivery - UK (new rule)" not in later_titles or "Delivery - UK" in later_titles:
        return _fail("Ten days from now, the search should find the new rule instead; got {}.".format(later_titles))
    france = search("I dropped my laptop and the screen cracked. Is that covered?", "FR", _later(0))
    if any(not r[0].endswith("France") for r in france) or not any(r[0] == "Warranty - France" for r in france):
        return _fail("The French customer should get French warranty rules; got {}.".format([r[0] for r in france]))
    return _ok("Today: {}. In ten days the new rule comes back instead. The French question finds {} - a "
               "customer in France never gets a rule written for the UK.".format(
                   ", ".join(r[0] + " - " + r[1] for r in today),
                   ", ".join(r[1] for r in france if r[0] == "Warranty - France")))


# -- The Answer with Its Link --------------------------------------------------


def _page_link(page_id: str) -> str:
    return os.environ.get("CONFLUENCE_URL", "") + "/wiki/spaces/POL/pages/" + page_id


@task("rule_in_ten_days", "Today's rule, and the rule in ten days", "grounded_answer",
      ["today_rows", "later_rows"])
def _rule_in_ten_days(today_rows: Any, later_rows: Any) -> Tuple[bool, str, str]:
    today = [r[0] for r in today_rows or []]
    later = [r[0] for r in later_rows or []]
    if "Delivery - UK" not in today or "Delivery - UK (new rule)" in today:
        return _fail("Today's search should find the delivery page that is valid now; got {}.".format(today))
    if "Delivery - UK (new rule)" not in later or "Delivery - UK" in later:
        return _fail("Ten days from now, the search should find the new rule instead; got {}.".format(later),
                     "later = date.today() + timedelta(days=10), and search the UK for that day.")
    return _ok("Today: Delivery - UK. In ten days: Delivery - UK (new rule). Nobody has to switch the rule on "
               "that day - the date filter does.")


@task("answer_with_links", "Claude answers from numbered pieces", "grounded_answer", ["answer", "Reply"])
def _answer_with_links(answer: Any, Reply: Any) -> Tuple[bool, str, str]:
    fields = set((transform_schema(Reply).get("properties") or {}).keys())
    if fields != {"text", "pieces"}:
        return _fail("The reply should have two fields, text and pieces; got {}.".format(sorted(fields)))
    france = {"market": "FR", "company": None, "roles": []}
    text, links = answer("I dropped my laptop and the screen cracked. Is that covered?", france)
    if not isinstance(text, str) or not isinstance(links, list):
        return _fail("answer() should return the text and the list of links.")
    if not links or any(link != _page_link("1008") for link in links):
        return _fail("The answer should carry the link of the French warranty page, and only it; got {}.".format(
            links), "url = found[number - 1][3]: pieces count from one, a list from zero.")
    if not re.search(r"\b(not|no)\b|n't", text.lower()):
        return _fail("The French warranty does not cover a cracked screen after a fall; the answer said: " + text)
    return _ok("Claude answered from the French warranty pieces, and our code added the link of their page: "
               "{}. The link came from our table, not from the model.".format(links[0]))


@task("price_from_atlas", "Descriptions from the copy, prices from Atlas", "grounded_answer", ["db", "answer"])
def _price_from_atlas(db: Any, answer: Any) -> Tuple[bool, str, str]:
    rows = db.execute("SELECT title, body, market, url FROM chunks WHERE section = 'Description'").fetchall()
    total = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if len(rows) != 22 or total != 69:
        return _fail("The copy should hold 47 policy chunks and 22 products; it holds {} chunks, {} of them "
                     "products.".format(total, len(rows)))
    if any(re.search(r"\d+\.\d\d", r[1]) for r in rows):
        return _fail("A product chunk should hold its description only - a price must never be copied.",
                     'The text of the chunk is product["description"].')
    if any(r[2] != "ALL" or r[3] is not None for r in rows):
        return _fail("A product chunk is for all markets, with no link.")
    germany = {"market": "DE", "company": None, "roles": []}
    text, links = answer("Which keyboard lights up in the dark, and what does it cost?", germany)
    if "79" not in text or "89" in text:
        return _fail("The answer should give today's price from Atlas, 79.00 EUR, not the export's 89.00; it "
                     "said: " + text, 'For a piece whose section is "Description", ask price(title, session).')
    if links:
        return _fail("A product description has no policy page, so the answer should have no source line.")
    return _ok("69 chunks, no price among them. The keyboard answer says 79.00 EUR - Atlas's price right now; "
               "the export still says 89.00.")


# -- The Return Window Changed Yesterday ---------------------------------------


@task("old_copy", "An answer from a two-day-old copy", "fresh_index", ["text", "links", "ours", "theirs"])
def _old_copy(text: Any, links: Any, ours: Any, theirs: Any) -> Tuple[bool, str, str]:
    if not links or links[0] != _page_link("1004"):
        return _fail("The first source should be the German returns page; got {}.".format(links),
                     'Ask for the market "DE".')
    if "14" not in str(text) and "fourteen" not in str(text).lower():
        return _fail("From the old copy, the answer should still speak of the 14-day window; it said: " + str(text))
    if ours != 3 or theirs != 4:
        return _fail("Our copy should hold version 3 of the page, and Confluence has version 4; got {} and "
                     "{}.".format(ours, theirs), "One page has many chunks: SELECT DISTINCT version ... WHERE "
                                                 "page = %s.")
    return _ok("The answer says 14 days, and its source is the page that now says 30. Our copy holds version 3, "
               "Confluence has version 4: the pieces were old, not the model.")


@task("freshness_test", "A test that compares the versions", "fresh_index", ["stale_pages", "first_run"])
def _freshness_test(stale_pages: Any, first_run: Any) -> Tuple[bool, str, str]:
    stale = stale_pages()
    if stale != ["Returns - Germany"]:
        return _fail("stale_pages() should name the one page that changed after the index; got {}.".format(stale),
                     'Compare indexed.get(page["id"]) with page["version"]["number"], and keep page["title"].')
    if first_run is not False:
        return _fail("The test should fail on the old copy - it should assert stale_pages() == [].")
    return _ok("1 failed: stale_pages() == ['Returns - Germany']. The test is red on the day our copy falls "
               "behind, before a customer gets the old window.")


@task("new_index", "Build the index again, then ask again", "fresh_index",
      ["stale_pages", "second_run", "text", "links"])
def _new_index(stale_pages: Any, second_run: Any, text: Any, links: Any) -> Tuple[bool, str, str]:
    if stale_pages() != [] or second_run is not True:
        return _fail("After a new index, no page should be stale and the test should pass.",
                     "Build the copy again with index().")
    if "30" not in str(text) and "thirty" not in str(text).lower():
        return _fail("The answer should now speak of the 30-day window; it said: " + str(text))
    if not links or links[0] != _page_link("1004"):
        return _fail("The answer should still link the German returns page; got {}.".format(links))
    return _ok("1 passed. The answer says 30 days, and the link under it now agrees with it.")


# -- A Return with an Attachment -----------------------------------------------

_SEVEN = ["order_number", "invoice_date", "item", "total", "currency", "product_type", "damage_visible"]


@task("read_file", "Claude reads one file into fields", "attachment", ["read", "found"])
def _read_file(read: Any, found: Any) -> Tuple[bool, str, str]:
    if sorted(found) != ["r10", "r12", "r13"] or any(sorted(f) != sorted(_SEVEN) for f in found.values()):
        return _fail("Each of the three returns should have the seven fields: five from the invoice, two from "
                     "the photo.")
    r10 = found["r10"]
    if r10["order_number"] != "DS-20530" or r10["total"] != "355.32" or r10["currency"] != "USD":
        return _fail("Return ten's invoice should read DS-20530, 355.32 USD; got {}.".format(r10))
    if found["r13"]["product_type"] is not None or found["r13"]["damage_visible"] is not None:
        return _fail("Return thirteen's photo is too dark: both photo fields should stay None, not a guess.")
    photo = read("data/attachments/r12_photo.jpg")
    if photo != {"product_type": "monitor", "damage_visible": True}:
        return _fail("Lea's photo should read as a monitor with damage visible; got {}.".format(photo),
                     'A photo goes as an image block with media type "image/jpeg".')
    return _ok("Six files, seven fields each return. Return thirteen's photo is too dark, and both photo fields "
               "came back None instead of a guess.")


@task("fields_alone", "The fields alone", "attachment", ["check_alone", "found"])
def _fields_alone(check_alone: Any, found: Any) -> Tuple[bool, str, str]:
    dark = check_alone(dict(found["r13"]))
    if dark != ["product_type missing", "damage_visible missing"]:
        return _fail("Two empty photo fields should give two reasons and stop there; got {}.".format(dark),
                     'The reason for an empty field is name + " missing".')
    if check_alone(dict(found["r12"])) != []:
        return _fail("Lea's fields alone hold no reason; got {}.".format(check_alone(dict(found["r12"]))))
    other = check_alone(dict(found["r12"], product_type="keyboard"))
    if other != ["the photo shows a keyboard"]:
        return _fail("A keyboard photo on a monitor return should give one reason; got {}.".format(other),
                     'The product type must be part of fields["item"].lower().')
    franc = check_alone(dict(found["r12"], currency="CHF", damage_visible=False))
    if franc != ["a currency DemoStore does not use", "no damage visible"]:
        return _fail("Francs and no damage should give two reasons; got {}.".format(franc))
    return _ok("Missing fields stop the check; a currency we do not use, a photo of something else and no visible "
               "damage each add one reason in plain words.")


@task("against_ledgerline", "The fields against Ledgerline", "attachment",
      ["check_return", "read", "returns", "found"])
def _against_ledgerline(check_return: Any, read: Any, returns: Any, found: Any) -> Tuple[bool, str, str]:
    cases = {c["id"]: c for c in returns}
    r10 = check_return(cases["r10"]["customer"], dict(found["r10"]))
    if r10 != ["total does not match", "item not on the order"]:
        return _fail("Return ten should have two reasons: the total and the item; got {}.".format(r10))
    if check_return(cases["r12"]["customer"], dict(found["r12"])) != []:
        return _fail("Lea's return should pass this check: her fields match what Ledgerline stored.",
                     'Compare the order\'s email with customer, and Decimal(fields["total"]) with the stored total.')
    seen = {}
    for name, reason in [("r09", "order not found"), ("r11", "date does not match"),
                         ("r15", "not this customer's order")]:
        case = cases[name]
        seen[name] = check_return(case["customer"], read(case["invoice"]) | read(case["photo"]))
        if reason not in seen[name]:
            return _fail("Return {} should give '{}'; got {}.".format(name, reason, seen[name]))
    return _ok("r10: {}. r12: no reason. And three more the check reads now: r09 {}, r11 {}, r15 {}.".format(
        r10, seen["r09"], seen["r11"], seen["r15"]))


# -- The Currency the Check Missed ---------------------------------------------


@task("score_attachments", "Fifteen returns, three runs, against the truth", "attachment_currency", ["before"])
def _score_attachments(before: Any) -> Tuple[bool, str, str]:
    runs, right, wrong = before.get("runs"), before.get("right") or {}, before.get("wrong")
    if len(runs or []) != 3:
        return _fail("score() should run three times.")
    if any(right.get(name) != 45 for name in _SEVEN):
        return _fail("Every field should be right in all 45 reads; got {}.".format(right),
                     'A field is right when str(fields[name]) == str(case["fields"][name]).')
    if wrong != ["r12", "r12", "r12"] or any(r["good"] != 14 or r["people"] != 6 for r in runs):
        return _fail("Each run should have 14 right decisions and 6 returns for a person, with r12 wrong; got "
                     "{} and {}.".format(runs, wrong), 'A decision is right when it equals case["decision"].')
    return _ok("Every field 45 of 45 - yet each run has 14 right decisions and only 6 returns for a person. The "
               "wrong one is the same every time: r12, Lea's monitor.")


@task("r12_compared", "What the check compared for r12", "attachment_currency", ["total", "currency", "row"])
def _r12_compared(total: Any, currency: Any, row: Any) -> Tuple[bool, str, str]:
    from decimal import Decimal
    if total != "355.32" or currency != "EUR":
        return _fail("Lea's invoice says 355.32 EUR; got {} {}.".format(total, currency))
    if row is None or len(row) != 3 or Decimal(str(row[2])) != Decimal("355.32"):
        return _fail("The row should hold three values, with the stored total 355.32; got {}.".format(row))
    return _ok("The invoice: 355.32 EUR. The row: the same number, and only three values - the query never asks "
               "for the currency. Nothing compares euros with dollars.")


@task("currency_fixed", "The amount together with its currency", "attachment_currency",
      ["after", "check_return", "read_both", "returns"])
def _currency_fixed(after: Any, check_return: Any, read_both: Any, returns: Any) -> Tuple[bool, str, str]:
    cases = {c["id"]: c for c in returns}
    lea = check_return(cases["r12"]["customer"], read_both(cases["r12"]))
    if lea != ["currency does not match"]:
        return _fail("Lea's return should now have one reason, the currency; got {}.".format(lea),
                     "Read i.curr_cd in the query, unpack it as stored_currency and compare it.")
    clean = check_return(cases["r01"]["customer"], read_both(cases["r01"]))
    if clean != []:
        return _fail("A clean return should still pass; r01 got {}.".format(clean))
    runs = after.get("runs") or []
    if after.get("wrong") or any(r["good"] != 15 or r["people"] != 7 for r in runs):
        return _fail("Every run should now have 15 right decisions and 7 for a person; got {}.".format(runs))
    return _ok("r12: currency does not match. Every run: 15 of 15, to a person: 7. 355 euros is not 355 dollars, "
               "even with the same digits.")


# -- The Adapter for Production ------------------------------------------------


@task("model_setting", "The model from a setting", "production_adapter", ["model_setting", "db"])
def _model_setting(model_setting: Any, db: Any) -> Tuple[bool, str, str]:
    before = os.environ.pop("LLM_MODEL", None)
    try:
        default = model_setting()
        os.environ["LLM_MODEL"] = "claude-haiku-5-5"
        chosen = model_setting()
    finally:
        os.environ.pop("LLM_MODEL", None)
        if before:
            os.environ["LLM_MODEL"] = before
    if default != "claude-sonnet-5-5":
        return _fail("Without the setting, the model should be Sonnet, as before; got {!r}.".format(default))
    if chosen != "claude-haiku-5-5":
        return _fail("With LLM_MODEL set, the model should be the setting; got {!r}.".format(chosen),
                     'os.environ.get("LLM_MODEL", "claude-sonnet-5-5")')
    rows = db.execute("SELECT model, cost FROM traces ORDER BY id DESC LIMIT 2").fetchall()
    if [r[0] for r in rows] != ["claude-haiku-5-5", "claude-sonnet-5-5"]:
        return _fail("The traces should show Haiku's call last and Sonnet's before it; got {}.".format(
            [r[0] for r in rows]))
    share = float(rows[0][1]) / float(rows[1][1]) if float(rows[1][1]) else 0
    return _ok("The same code, two models: Sonnet without the setting, Haiku with it. Haiku's call cost about "
               "1/{} of Sonnet's.".format(round(1 / share) if share else "?"))


@task("client_limits", "A time limit and the SDK's retries", "production_adapter", ["make_client"])
def _client_limits(make_client: Any) -> Tuple[bool, str, str]:
    made = make_client()
    limit = getattr(made, "timeout", None)
    limit = getattr(limit, "read", limit)
    if not isinstance(limit, (int, float)) or not 5 <= float(limit) <= 30:
        return _fail("One try should have a time limit fit for a chat, 15 seconds; got {}.".format(limit))
    if getattr(made, "max_retries", None) != 2:
        return _fail("The client should retry twice after the first try; got {}.".format(
            getattr(made, "max_retries", None)))
    return _ok("timeout={}, max_retries=2, written on the client where everyone sees them - instead of the "
               "SDK's ten minutes.".format(limit))


@task("busy_retries", "A Claude that is always busy", "production_adapter", ["busy_error", "make_client"])
def _busy_retries(busy_error: Any, make_client: Any) -> Tuple[bool, str, str]:
    if getattr(busy_error, "status_code", None) != 429:
        return _fail("After the last try, the SDK should raise the error it got: a rate limit error, 429; got "
                     "{!r}.".format(busy_error), 'Point ANTHROPIC_BASE_URL at "http://127.0.0.1:8050".')
    saved = {n: os.environ.get(n) for n in ["ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"]}
    os.environ.update(ANTHROPIC_BASE_URL="http://127.0.0.1:8050", ANTHROPIC_API_KEY="test")
    try:
        busy = make_client()
        seen = stand_in_requests("http://127.0.0.1:8050")
        try:
            busy.messages.create(model="claude-sonnet-5-5", max_tokens=100,
                                 messages=[{"role": "user", "content": "Where is my order DS-20417?"}])
        except Exception:  # noqa: BLE001 - the 429 we expect
            pass
        tries = stand_in_requests("http://127.0.0.1:8050") - seen
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
    if isinstance(busy, MockAnthropic) and tries != 3:
        return _fail("The stand-in should see three requests - the first and two retries; it saw {}.".format(tries))
    return _ok("Three requests, three times 429, one second apart, then anthropic.RateLimitError - retries we "
               "never wrote. Nothing in our code catches that error yet.")


# -- When Claude Does Not Answer -----------------------------------------------


class _Patch:
    """A small monkeypatch for the checks."""

    def __init__(self) -> None:
        self.saved: List[Tuple[Any, str, Any]] = []

    def setattr(self, target: Any, name: str, value: Any) -> None:
        self.saved.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self) -> None:
        for target, name, value in reversed(self.saved):
            setattr(target, name, value)


def _run_patched(test: Any) -> Optional[BaseException]:
    patch = _Patch()
    try:
        test(patch)
    except BaseException as error:  # noqa: BLE001 - what the test raised is the answer
        return error
    finally:
        patch.undo()
    return None


@task("down_test", "A test: Claude is down, a person takes over", "no_answer", ["test", "first_run"])
def _down_test(test: Any, first_run: Any) -> Tuple[bool, str, str]:
    error = _run_patched(test)
    if error is None or first_run is not False:
        return _fail("Before the fix, the test should fail: the service answers 500 to the customer.")
    if not isinstance(error, AssertionError):
        return _fail("The test should fail on its assert, not with {}: {}.".format(type(error).__name__, error),
                     "max_retries=0, and raise_server_exceptions=False so the 500 comes back as the customer "
                     "gets it.")
    return _ok("1 failed: the service answered 500, an internal server error - an error page for the customer, "
               "and nobody at DemoStore is told.")


@task("no_answer_error", "One error of our own in the adapter", "no_answer", ["busy_error"])
def _no_answer_error(busy_error: Any) -> Tuple[bool, str, str]:
    llm = sys.modules.get("llm")
    if type(busy_error).__name__ != "NoAnswer" or str(busy_error) != "Claude answered 429":
        return _fail("After the SDK's retries, the busy stand-in should give our own error, NoAnswer: Claude "
                     "answered 429; got {}: {}.".format(type(busy_error).__name__, busy_error))
    saved = llm.client
    try:
        llm.client = Anthropic(api_key="test", base_url="http://127.0.0.1:9", max_retries=0)
        try:
            llm.ask("Where is my order?")
            down = None
        except Exception as error:  # noqa: BLE001
            down = error
        llm.client = saved
        try:
            llm.call(None, model="claude-haiku-5-5", max_tokens=0,
                     messages=[{"role": "user", "content": "Where is my order?"}])
            bad = None
        except Exception as error:  # noqa: BLE001
            bad = error
    finally:
        llm.client = saved
    if type(down).__name__ != "NoAnswer":
        return _fail("No connection should become NoAnswer too; got {}.".format(type(down).__name__),
                     "except APIConnectionError: raise NoAnswer(...)")
    if type(bad).__name__ == "NoAnswer" or getattr(bad, "status_code", None) != 400:
        return _fail("A 400 is a mistake in our own request: it should go up unchanged; got {}.".format(
            type(bad).__name__))
    return _ok("llm.NoAnswer: Claude answered 429 - and NoAnswer for no connection too. A 400, our own bug, goes "
               "up as it is.")


@task("handoff_in_chat", "The chat service hands the chat to a person", "no_answer",
      ["second_run", "down", "app"])
def _handoff_in_chat(second_run: Any, down: Any, app: Any) -> Tuple[bool, str, str]:
    if second_run is not True:
        return _fail("After the fix, the test should pass.", "except NoAnswer: return the HANDOFF text with "
                                                             "intent=None.")
    if down.status_code != 200 or "a person" not in down.json().get("reply", ""):
        return _fail("With the busy stand-in, the customer should get 200 and the hand-off text; got {}.".format(
            down.status_code))
    client_class = getattr(sys.modules.get("fastapi.testclient"), "TestClient", TestClient)
    normal = client_class(app).post("/chat", json={"message": "Where is my order DS-20417?"})
    if normal.status_code != 200 or not normal.json().get("intent"):
        return _fail("With Claude answering, a chat message should still get a normal reply with its intent.")
    return _ok("1 passed. Busy or out of reach, the customer gets 200 and the hand-off text, and the log line "
               "names the chat; with Claude answering, nothing changes.")


# -- The Same Conversations on a Local Model ----------------------------------


@task("second_road", "A second road in the adapter", "local_model", ["shape_error", "db"])
def _second_road(shape_error: Any, db: Any) -> Tuple[bool, str, str]:
    if not isinstance(shape_error, ValueError) or "did not answer in the shape" not in str(shape_error):
        return _fail("Without a schema in Ollama's request, the small model answers in plain sentences, and the "
                     "check should raise: '... did not answer in the shape we asked for'; got {!r}.".format(
                         shape_error), 'A model name that starts with "local/" goes to ask_local().')
    rows = db.execute("SELECT model, answer FROM traces ORDER BY id DESC LIMIT 2").fetchall()
    if [r[0] for r in rows] != ["llama3.2:3b", "llama3.2:3b"]:
        return _fail("The traces should hold two calls to llama3.2:3b, one per try; got {}.".format(
            [r[0] for r in rows]), "record() after each try, with Ollama's own model name.")
    text = sys.modules["llm"].ask("Say hello to a DemoStore customer in five words.", model="local/llama3.2:3b")
    if not isinstance(text, str) or text.startswith("{"):
        return _fail("A question without a schema should get the text back.")
    return _ok("{} Two calls in the traces, each a plain sentence: {!r}... - the model had no shape to "
               "follow.".format(shape_error, rows[0][1][:50]))


@task("format_schema", "The schema, in Ollama's format", "local_model", ["answers"])
def _format_schema(answers: Any) -> Tuple[bool, str, str]:
    need = {"summary", "intent", "order_number", "needs_human", "language"}
    if len(answers or []) != 3 or any(not need <= set(a) for a in answers):
        return _fail("Three answers, each with every field of our schema.", 'request["format"] = schema')
    first = answers[0]
    if first["intent"] != "order_status" or first["order_number"] != "DS-20417":
        return _fail("The first one should be order status with DS-20417; got {}.".format(first))
    return _ok("Three answers, each in our shape; the first one is order status with DS-20417. Whether they are "
               "right in general is what Task 3 measures.")


@task("local_compare", "Forty conversations, three models", "local_model", ["table"])
def _local_compare(table: Any) -> Tuple[bool, str, str]:
    names = ["claude-haiku-5-5", "local/llama3.2:3b", "local/qwen3:8b"]
    if sorted(table) != sorted(names):
        return _fail("The table should have the three models.")
    mean = {n: sum(table[n]["rights"]) / 3 for n in names}
    haiku, llama, qwen = (table[n] for n in names)
    if mean["claude-haiku-5-5"] < 35 or haiku["missed"] > 2:
        return _fail("Haiku should get nearly all forty right and almost never miss a hand-off; got {}.".format(
            haiku))
    if not 22 <= mean["local/llama3.2:3b"] <= 32 or llama["extra"] < 40:
        return _fail("The small model should get about two in three right and send many to a person for "
                     "nothing; got {}.".format(llama),
                     'extra is person and not chat["needs_human"].')
    if not 20 <= mean["local/qwen3:8b"] <= 31 or qwen["missed"] < 2:
        return _fail("The larger model should get about two in three right and miss some who needed a person; "
                     "got {}.".format(qwen), 'missed is chat["needs_human"] and not person.')
    if llama["per_1000"] or qwen["per_1000"]:
        return _fail("A local call costs zero dollars per call.")
    return _ok("Haiku {:.0f} of 40, missed {}, extra {}. llama3.2:3b {:.0f}, extra {}. qwen3:8b {:.0f}, missed "
               "{}. Not good enough for the intent check - and zero dollars per call is not free.".format(
                   mean["claude-haiku-5-5"], haiku["missed"], haiku["extra"], mean["local/llama3.2:3b"],
                   llama["extra"], mean["local/qwen3:8b"], qwen["missed"]))


# -- Pilot Metrics from Traces -------------------------------------------------


@task("naive_count", "One row per chat, and a first number", "pilot_metrics", ["naive", "db"])
def _naive_count(naive: Any, db: Any) -> Tuple[bool, str, str]:
    chats = db.execute("SELECT count(*) FROM chats").fetchone()[0]
    if chats != 35:
        return _fail("The chats view should have one row for each of the 35 chats; it has {}.".format(chats),
                     "Keep only the calls WHERE conversation IS NOT NULL, grouped by conversation.")
    if tuple(naive) != (35, 13):
        return _fail("35 chats, and 13 ended without a person; got {}.".format(tuple(naive)),
                     "handed looks for '%\"needs_human\":true%'; FILTER (WHERE NOT handed).")
    return _ok("35 chats, 13 of them without a person - the number many tools report as resolved by the bot. "
               "But a customer who gave up also ended without a person.")


@task("last_replies", "What those customers saw last", "pilot_metrics", ["replies"])
def _last_replies(replies: Any) -> Tuple[bool, str, str]:
    if len(replies or []) != 13:
        return _fail("There should be 13 last replies, one for each chat without a person; got {}.".format(
            len(replies or [])))
    if not str(replies[0]).startswith("The latest status for EP-7718455"):
        return _fail("The replies should come newest-first per chat, in the order the chats began; the first is "
                     "{!r}.".format(replies[0]), "array_agg(answer ORDER BY id DESC), ORDER BY started.")
    if not any(str(r).startswith("I can't tell you yes or no") for r in replies):
        return _fail("One of the last replies should be 'I can't tell you yes or no...'.")
    return _ok("Some replies answer the question; others say \"I can't tell you yes or no\". A chat without a "
               "person is not yet a resolved chat.")


@task("three_outcomes", "One outcome for every chat", "pilot_metrics", ["counts", "db"])
def _three_outcomes(counts: Any, db: Any) -> Tuple[bool, str, str]:
    want = {"handed to a person": 22, "resolved": 8, "left without an answer": 5}
    if dict(counts) != want:
        return _fail("The outcomes should be 22 handed to a person, 8 resolved, 5 left without an answer; got "
                     "{}.".format(dict(counts)), "answered looks for '%tool_result%'; topics reads only the "
                                                 "answers LIKE '{\"summary\"%'; came back within interval "
                                                 "'7 days'.")
    total = db.execute("SELECT count(*), count(DISTINCT conversation) FROM outcomes").fetchone()
    if tuple(total) != (35, 35):
        return _fail("Every chat should have exactly one outcome.")
    return _ok("22 handed to a person, 8 resolved, 5 left without an answer - all 35 chats, each once. Resolved is "
               "eight, not thirteen.")


# -- Why Chats Go to a Person --------------------------------------------------


@task("handoff_reasons", "Why a person took over", "handoff_reasons", ["reasons"])
def _handoff_reasons(reasons: Any) -> Tuple[bool, str, str]:
    want = {"order_status": 11, "return_request": 5, "other": 3, "product_question": 3}
    if dict(reasons) != want:
        return _fail("The 22 hand-offs should split into order_status 11, return_request 5, other 3 and "
                     "product_question 3; got {}.".format(dict(reasons)),
                     "reason is min(answer::jsonb ->> 'intent') FILTER (WHERE answer LIKE "
                     "'%\"needs_human\":true%').")
    return _ok("Eleven order chats - late, lost or partly missing parcels, angry customers - five returns, three "
               "other, three product questions. Read with their reasons, not as one number to push down.")


@task("product_questions", "The product questions that went to a person", "handoff_reasons", ["summaries"])
def _product_questions(summaries: Any) -> Tuple[bool, str, str]:
    if len(summaries or []) != 3 or any(not isinstance(s, str) for s in summaries):
        return _fail("Three summaries, one for each product question that went to a person; got {}.".format(
            summaries), "answer::jsonb ->> 'summary', reason = 'product_question'.")
    if not all(re.search(r"twice|three times|again|without", s) for s in summaries):
        return _fail("Each of the three customers asked again without an answer; read the summaries.")
    return _ok("All three asked again, got no answer and grew angry: stock, specs, a laptop suggestion - a tool "
               "our pilot is missing, not a hand-off to avoid.")


@task("resolved_cost", "What one resolved chat costs", "handoff_reasons",
      ["per_chat", "per_resolved", "minutes_back"])
def _resolved_cost(per_chat: Any, per_resolved: Any, minutes_back: Any) -> Tuple[bool, str, str]:
    try:
        chat, resolved = float(per_chat), float(per_resolved)
    except (TypeError, ValueError):
        return _fail("per_chat and per_resolved should be numbers.")
    if abs(chat - 0.0131) > 0.00005:
        return _fail("One chat should cost about 0.0131 dollars; got {}.".format(per_chat))
    if abs(resolved - 0.0573) > 0.00005:
        return _fail("One resolved chat should cost about 0.0573 dollars; got {}.".format(per_resolved),
                     "Divide the cost of all the chats by the resolved ones only: FILTER (WHERE outcome = "
                     "'resolved').")
    if minutes_back != 32:
        return _fail("Eight resolved chats at four minutes each give 32 minutes back; got {}.".format(minutes_back))
    return _ok("0.0131 dollars a chat, 0.0573 a resolved chat - more than four times as much - and 32 minutes back "
               "for the team.")


# -- The Sponsor Report ---------------------------------------------------------


@task("fair_cost", "The cost of one truly resolved chat", "sponsor_report", ["billed", "ours", "product"])
def _fair_cost(billed: Any, ours: Any, product: Any) -> Tuple[bool, str, str]:
    if billed != 13:
        return _fail("A ready product bills every chat without a person: 8 resolved plus 5 left without an answer; "
                     "got {}.".format(billed))
    try:
        ours, product = float(ours), float(product)
    except (TypeError, ValueError):
        return _fail("Our line and the product's line should be numbers.")
    if abs(ours - 0.0573) > 0.00005:
        return _fail("Our pilot's line is the cost of one resolved chat, 0.0573; got {}.".format(ours))
    if abs(product - 13 * 0.99 / 8) > 0.001:
        return _fail("The product's line is its bill for 13 chats, divided by the 8 truly resolved; got {}.".format(
            product))
    return _ok("Our pilot $0.0573, a person $7, a ready product ${:.2f} - not 99 cents, because it bills 13 chats "
               "and only 8 were truly resolved.".format(product))


@task("order_criterion", "Where is my order: the success criterion", "sponsor_report", ["pilot"])
def _order_criterion(pilot: Any) -> Tuple[bool, str, str]:
    if (pilot.get("orders"), pilot.get("orders_resolved")) != (18, 5):
        return _fail("18 chats began with an order question, and 5 of them were resolved; got {} and {}.".format(
            pilot.get("orders"), pilot.get("orders_resolved")),
            "The first intent: (array_agg(... ORDER BY id))[1]; then intent = 'order_status'.")
    return _ok("5 of 18 \"where is my order\" chats resolved, against a target of at least half. Bad news - and it "
               "goes to Lena this week.")


@task("weekly_update", "The weekly update, from the same numbers", "sponsor_report", ["report"])
def _weekly_update(report: Any) -> Tuple[bool, str, str]:
    for line in ["Resolved: 8 of 35. To a person: 22.", "Left without an answer: 5.",
                 "Where is my order: 5 of 18 resolved. Target: at least half.",
                 "One resolved chat: $0.0573. One contact with a person: $7.",
                 "Time back for the team: 32 minutes."]:
        if line not in str(report):
            return _fail("sponsor-report.md should say: " + line)
    return _ok("sponsor-report.md is ready: the numbers from numbers(), the same function as the page, and our "
               "words around them - the risk, its owner and the decision we need.")


# -- The Launch Switch ---------------------------------------------------------


@task("launch_tables", "The settings and the log, in our database", "launch_switch", ["db"])
def _launch_tables(db: Any) -> Tuple[bool, str, str]:
    row = db.execute("SELECT percent, live FROM launch").fetchone()
    if row is None or row[0] != 5 or row[1] is not True and row[1] != 1:
        return _fail("The launch table should start with five percent, and live; got {}.".format(row))
    try:
        db.execute("SELECT at, conversation, visitor, team FROM launch_log LIMIT 1").fetchall()
    except Exception as error:  # noqa: BLE001 - a missing column
        return _fail("launch_log should have the time, the chat, the visitor and the team: {}.".format(error))
    return _ok("(5, True): five percent, and live - in a table the person on call can change without a release. "
               "launch_log is ready for both groups.")


@task("random_split", "A first route, with a random number", "launch_switch", ["by_chance"])
def _random_split(by_chance: Any) -> Tuple[bool, str, str]:
    messages = (by_chance.get("assistant") or (0, 0))[0]
    if not 8 <= messages <= 60:
        return _fail("About five in a hundred messages should go to the assistant; got {} of 600.".format(messages),
                     "random.random() * 100 < percent")
    if by_chance.get("both", 0) < 5:
        return _fail("With a new random number on every message, many visitors should meet both teams.")
    return _ok("{} messages to the assistant - about five in a hundred - but {} visitors met both groups: the team "
               "changes from message to message.".format(messages, by_chance["both"]))


@task("hash_split", "The group from who the visitor is", "launch_switch", ["by_visitor", "bucket"])
def _hash_split(by_visitor: Any, bucket: Any) -> Tuple[bool, str, str]:
    if bucket("test-0") != 93 or bucket("v-1001") != 0:
        return _fail("test-0 should be in bucket 93 and v-1001 in bucket 0; got {} and {}.".format(
            bucket("test-0"), bucket("v-1001")),
            "int(hashlib.sha256(visitor.encode()).hexdigest(), 16) % 100")
    if by_visitor.get("assistant") != (27, 9) or by_visitor.get("both") != 0:
        return _fail("The hash should give the assistant 27 messages from 9 visitors, and nobody in both groups; "
                     "got {}.".format(by_visitor))
    return _ok("27 messages from 9 visitors - three each - and no visitor in both groups. test-0 is always bucket "
               "93, so it always stays with people.")


# -- The Control Group and the Kill Switch -------------------------------------


def _sim_queue(conversation: str) -> Optional[Dict[str, Any]]:
    """The live chat of one conversation in the ServiceNow stand-in (None with the real one)."""
    if not getattr(sys.modules.get("httpx"), "__demostore_lab__", False):
        return None
    return _SN_STATE["live"].get(conversation, {})


@task("to_person", "To a person, as before the assistant", "kill_switch", ["to_person"])
def _to_person(to_person: Any) -> Tuple[bool, str, str]:
    to_person("lab-check-1", "One more message for the queue.")
    chat = _sim_queue("lab-chat-1")
    if chat is not None:
        if len(chat.get("messages") or []) < 2 or "Hi, a test message for the support team." not in chat["messages"]:
            return _fail("Both messages of lab-chat-1 should wait in one live chat; got {}.".format(chat),
                         "Send the conversation as u_conversation and the message as short_description.")
        return _ok("{} is waiting for an agent with both messages: one conversation, one chat in ServiceNow.".format(
            chat["number"]))
    return _ok("The messages reached ServiceNow's live queue.")


@task("control_group", "The chat service asks route about every message", "kill_switch",
      ["down_test", "control", "db"])
def _control_group(down_test: Any, control: Any, db: Any) -> Tuple[bool, str, str]:
    if down_test is not True:
        return _fail("The test with visitor v-1001 should pass: the assistant group, Claude down, a person takes "
                     "over.", "route(session_id, body.visitor or session_id)")
    if control.status_code != 200:
        return _fail("A message from the control group should get an answer; got {}.".format(control.status_code))
    body = control.json()
    if body.get("team") != "control" or body.get("reply") != PERSON_REPLY or body.get("intent") is not None:
        return _fail("Visitor test-0 is in the control group: team control, the person reply, no intent; got "
                     "{}.".format(body), 'if team == "control": reply=PERSON')
    row = db.execute("SELECT team FROM launch_log WHERE conversation = %s", (body["session_id"],)).fetchone()
    if row is None or row[0] != "control":
        return _fail("The control group's message should leave its row in the launch log too.")
    chat = _sim_queue(body["session_id"])
    if chat is not None and not chat.get("messages"):
        return _fail("The control group's message should wait for a person in ServiceNow.")
    return _ok("1 passed for v-1001. Visitor test-0 got team control and \"{}\" at once - no call to Claude - and "
               "the chat waits for an agent.".format(PERSON_REPLY))


PERSON_REPLY = "Thank you. A person from our team will answer you here."


@task("kill_switch_drill", "The kill switch, tried like the person on call", "kill_switch",
      ["during", "switch", "db"])
def _kill_switch_drill(during: Any, switch: Any, db: Any) -> Tuple[bool, str, str]:
    body = during.json() if during.status_code == 200 else {}
    if body.get("team") != "control" or body.get("reply") != PERSON_REPLY:
        return _fail("With the switch off, v-1001 - a visitor of the assistant group - should get a person; got "
                     "{}.".format(body or during.status_code), '"UPDATE launch SET live = false"')
    row = db.execute("SELECT percent, live FROM launch").fetchone()
    if not row or not row[1]:
        return _fail("After the drill, the switch should be on again; the row is {}.".format(row),
                     '"UPDATE launch SET live = true"')
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        switch("7")
        moved = db.execute("SELECT percent FROM launch").fetchone()[0]
        switch("5")
    if moved != 7:
        return _fail("Any other value should set the percent; switch(\"7\") gave {}.".format(moved))
    return _ok("Off: the very next message from v-1001 went to a person, with no restart and no release. On again: "
               "(5, True). The person on call can stop the assistant in seconds.")


install()
