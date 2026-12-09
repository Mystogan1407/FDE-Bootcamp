"""Talk to the model: one function for every call.

The model is served by NVIDIA NIM through its OpenAI-compatible API. The rest of the code still
speaks the Anthropic message shape (content blocks, `stop_reason`, `usage.input_tokens`), so
`client.messages.create` below translates both ways and nothing else had to change.
"""
import json
import os
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

import traces

load_dotenv()
BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
MODEL = os.environ.get("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# US dollars per million tokens (input, output), per model. NVIDIA's hosted free tier has no price: 0.
# A model missing here is stored with no cost, never with a guessed one.
PRICES = {"nvidia/nemotron-3.5-lightning-30b-a3b": (0.0, 0.0)}


def _to_openai_messages(system, messages):
    """Anthropic-shaped messages (text, tool_use and tool_result blocks) as OpenAI chat messages."""
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
        elif m["role"] == "assistant":
            texts = [b.text for b in content if b.type == "text"]
            calls = [{"id": b.id, "type": "function",
                      "function": {"name": b.name, "arguments": json.dumps(b.input)}}
                     for b in content if b.type == "tool_use"]
            msg = {"role": "assistant", "content": "".join(texts) or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # the user turn that carries tool results
            for b in content:
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
    return out


class _Messages:
    """`client.messages.create(...)` with Anthropic's arguments and Anthropic's response shape."""

    def __init__(self):
        self.api = OpenAI(base_url=BASE_URL, api_key=os.environ.get("NVIDIA_API_KEY") or "unset")

    def create(self, model, max_tokens, messages, system=None, tools=None, output_config=None, **_):
        # The model reasons first and the reasoning eats max_tokens (an empty answer); this one is a lookup bot, so no thinking.
        args = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        if tools:
            args["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}}
                for t in tools]
        schema = ((output_config or {}).get("format") or {}).get("schema")
        if schema:
            args["extra_body"]["guided_json"] = schema
        reply = self.api.chat.completions.create(
            model=model, max_tokens=max_tokens, messages=_to_openai_messages(system, messages), **args)
        choice = reply.choices[0]
        blocks = [SimpleNamespace(type="text", text=choice.message.content or "")]
        calls = choice.message.tool_calls or []
        for call in calls:
            blocks.append(SimpleNamespace(type="tool_use", id=call.id, name=call.function.name,
                                          input=json.loads(call.function.arguments or "{}")))
        if calls:
            blocks = blocks[1:] if not blocks[0].text else blocks
        usage = SimpleNamespace(input_tokens=reply.usage.prompt_tokens, output_tokens=reply.usage.completion_tokens)
        return SimpleNamespace(content=blocks, stop_reason="tool_use" if calls else "end_turn", usage=usage)


client = SimpleNamespace(messages=_Messages())


def cost(model, usage):
    """The cost of one call from its tokens, or None for a model with no price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


def ask(prompt, schema=None, model=MODEL, usage=None):
    """Send one prompt. Return the text, or a dict that fits the schema."""
    config = {"effort": "low"}
    if schema:
        config["format"] = {"type": "json_schema", "schema": schema}
    response = client.messages.create(
        model=model,
        max_tokens=1000,
        output_config=config,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        traces.record("ask", model, prompt, f"refusal: {response.stop_details.category}",
                      response.usage, cost(model, response.usage))
        raise ValueError(response.stop_details.category)
    if usage is not None:
        usage.append(response.usage)
    text = response.content[-1].text
    traces.record("ask", model, prompt, text, response.usage, cost(model, response.usage))
    if schema:
        return json.loads(text)
    return text


def chat(system, tools, messages, usage=None):
    """One turn of the tool-using conversation. Return the response."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        output_config={"effort": "low"},
        system=system,
        tools=tools,
        messages=messages,
    )
    if usage is not None:
        usage.append(response.usage)
    traces.record("chat", MODEL, {"system": system, "messages": messages}, response.content,
                  response.usage, cost(MODEL, response.usage))
    return response
