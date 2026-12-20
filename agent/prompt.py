"""Prompts and JSON schemas shared by the benchmarks and the agent loop.

Static parts (system prompt, instruction) come first so prefix caching can reuse them;
the per-step camera frame comes last.
"""
from __future__ import annotations

_ROLE = (
    "You control a robot arm that sorts objects on a conveyor belt. "
    "Actions: pick (put into the collection box), sweep (push off the belt), ignore (let it pass). "
)
SYSTEM = _ROLE + "Answer in JSON only."
# "JSON only" made the model skip the reasoning in cot mode (E1, 2026-10-19), so cot gets its own.
SYSTEM_COT = _ROLE + "Reason briefly before answering, then finish with the JSON."

DEFAULT_INSTRUCTION = "Pick the red box, sweep the blue box, ignore everything else."

_DECISION_ITEM = {
    "type": "object",
    "properties": {
        "object": {"type": "string"},
        "action": {"type": "string", "enum": ["pick", "sweep", "ignore"]},
        "point": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
    },
    "required": ["object", "action", "point"],
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": _DECISION_ITEM}},
    "required": ["decisions"],
}

# E4: drop the object name to shorten the 32B output (decode is ~22 ms/token).
SHORT_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": {
        "type": "object",
        "properties": {k: _DECISION_ITEM["properties"][k] for k in ("action", "point")},
        "required": ["action", "point"],
    }}},
    "required": ["decisions"],
}

ACT_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": {
        **_DECISION_ITEM,
        "properties": {**_DECISION_ITEM["properties"], "action": {"type": "string", "enum": ["pick", "sweep"]}},
    }}},
    "required": ["decisions"],
}

REASON_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "decisions": {"type": "array", "items": _DECISION_ITEM}},
    "required": ["reason", "decisions"],
}

# Asking for one-line JSON in the prompt cuts the 32B output from ~110 to ~65 tokens (E0).
# Forbidding whitespace in the grammar instead makes the model emit an empty list, so don't.
COMPACT = " Output compact single-line JSON without spaces or newlines."

# Output modes for E1: (text appended to the instruction, json schema or None, max_tokens)
OUTPUT_MODES = {
    "json": ("For each object give its name, the action, and its center point [x, y]." + COMPACT,
             DECISION_SCHEMA, 160),
    "json_short": ("For each object give the action and its center point [x, y]." + COMPACT, SHORT_SCHEMA, 128),
    # The controller does nothing for "ignore", so only actionable objects need to be emitted.
    "json_act": ("List only the objects to pick or sweep (leave out the others), each with its name, the action, "
                 "and its center point [x, y]. If there are none, return an empty list." + COMPACT, ACT_SCHEMA, 128),
    "json_reason": ("First give a one-sentence reason (under 20 words), then for each object its name, "
                    "the action, and its center point [x, y]." + COMPACT, REASON_SCHEMA, 224),
    "cot": ("Think step by step: describe the scene, decide what each object needs, then end with the JSON "
            '{"decisions": [{"object": ..., "action": ..., "point": [x, y]}]}.', None, 512),
}


def build_messages(image_url: str | None, instruction: str = DEFAULT_INSTRUCTION, mode: str = "json") -> list[dict]:
    """System + instruction first (cacheable prefix), then the current frame."""
    suffix = OUTPUT_MODES[mode][0]
    content: list[dict] = [{"type": "text", "text": f"Instruction: {instruction}\n{suffix}"}]
    if image_url is not None:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    return [{"role": "system", "content": SYSTEM_COT if mode == "cot" else SYSTEM}, {"role": "user", "content": content}]
