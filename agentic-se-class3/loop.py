"""The agent loop.

One attempt = one call to run_agent(). It repeats these steps:

  1. Ask the model for a reply. This counts as ONE step (including the request that
     produces the final answer).
  2. Validate the reply. It must be one JSON object that is either
         {"tool": "<registered name>", "args": {...valid args...}}
     or  {"final": {...}}
     Anything else is a malformed reply and the attempt stops (status malformed_reply).
     The tool handler is never called for an invalid request.
  3. For a valid tool request: run the tool, and send the result back to the model as an
     OBSERVATION message. If the tool raises, the exception becomes a structured error
     observation, so the model can recover while steps remain.
  4. Stop on a valid final answer (completed), a malformed reply (malformed_reply),
     the step cap (step_limit) or a failing model call (model_error).

The model is injected, so tests use a scripted model and evaluation uses a local one.
run_agent returns one JSON-serialisable record, ready to append to a JSONL file.
"""
from __future__ import annotations

import copy
import json
import re
import time
import uuid
from pathlib import Path

from ledger import cost_usd
from tools import ToolRegistry

STATUSES = ("completed", "malformed_reply", "step_limit", "model_error")
ALLOWED_KEYS = {"tool", "args", "final", "thought"}
OBSERVATION_PREFIX = "OBSERVATION "
DEFAULT_MAX_STEPS = 8


class MalformedReply(Exception):
    """The model's reply is not a valid tool request or final answer."""


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

SYSTEM_TEMPLATE = """You answer questions about a fixed collection of 50 domain-name notices (IDs N001 to N050).
You can only learn about the notices by calling the tools below. Never guess or invent notice contents.

TOOLS
<<TOOLS>>

HOW TO REPLY
Every reply must be exactly ONE JSON object and nothing else (no prose, no code fences).
To call a tool:      {"tool": "<tool name>", "args": {"<argument>": <value>}}
To give the answer:  {"final": {<fields described in the question>}}
- Call one tool per reply. After each call you receive a message starting with OBSERVATION that holds the tool result.
- If an observation has "ok": false, read the error. A temporary error such as a timeout can be retried with the same call; a not_found error means the notice does not exist.
- You have at most <<MAX_STEPS>> replies in total, and the reply that contains your final answer counts too. Do not waste steps.

ANSWER RULES
- Dates are ISO format YYYY-MM-DD (for example 2026-06-09), whatever format the notice uses.
- Amounts are plain numbers without thousands separators (4345.63, not 4,345.63). Currency is a 3-letter code such as GBP.
- "deadline" is the date by which the recipient must act or by which the domain expires. It is NOT the date the notice was issued.
- Use null when the notice does not state a value. Never invent a value.
"""


def build_system_prompt(registry: ToolRegistry, max_steps: int) -> str:
    return (SYSTEM_TEMPLATE.replace("<<TOOLS>>", registry.describe())
            .replace("<<MAX_STEPS>>", str(max_steps)))


# --------------------------------------------------------------------------
# Reply validation
# --------------------------------------------------------------------------

def default_final_validator(final) -> str | None:
    """Return None if the final answer is acceptable, otherwise the reason it is not."""
    if not isinstance(final, dict):
        return "final must be a JSON object"
    if not final:
        return "final must not be empty"
    return None


_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_reply(text, registry: ToolRegistry, final_validator=default_final_validator) -> dict:
    """Validate one model reply. Returns {"kind": "tool", ...} or {"kind": "final", ...}.

    Raises MalformedReply with a human-readable reason otherwise.
    """
    if not isinstance(text, str):
        raise MalformedReply(f"model reply is not text (got {type(text).__name__})")
    body = text.strip()
    fence = _FENCE_RE.match(body)
    if fence:                       # tolerate a ```json ... ``` wrapper around one object
        body = fence.group(1)
    if not body:
        raise MalformedReply("empty reply")
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        raise MalformedReply(f"reply is not valid JSON ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise MalformedReply("reply must be a JSON object")
    unknown = sorted(set(obj) - ALLOWED_KEYS)
    if unknown:
        raise MalformedReply(f"unexpected key(s) in reply: {', '.join(unknown)}")
    has_tool, has_final = "tool" in obj, "final" in obj
    if has_tool and has_final:
        raise MalformedReply("reply has both 'tool' and 'final'")
    if not has_tool and not has_final:
        raise MalformedReply("reply has neither 'tool' nor 'final'")

    if has_final:
        if "args" in obj:
            raise MalformedReply("'args' is only allowed together with 'tool'")
        problem = final_validator(obj["final"])
        if problem:
            raise MalformedReply(f"invalid final answer: {problem}")
        return {"kind": "final", "final": obj["final"]}

    name = obj["tool"]
    if not isinstance(name, str):
        raise MalformedReply("'tool' must be a string")
    spec = registry.get(name)
    if spec is None:
        raise MalformedReply(f"unknown tool {name!r}; available: {', '.join(registry.names())}")
    args = obj.get("args", {})
    problems = spec.validate_args(args)
    if problems:
        raise MalformedReply(f"invalid arguments for {name}: " + "; ".join(problems))
    return {"kind": "tool", "tool": name, "args": args, "spec": spec}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _count(value):
    """A token count is a real int or None (unknown). Never a made-up 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _split_reply(raw):
    """Model output -> (text, usage). A bare string means usage is unknown."""
    if isinstance(raw, dict):
        return raw.get("content"), {"input": _count(raw.get("prompt_tokens")),
                                    "output": _count(raw.get("completion_tokens"))}
    return raw, {"input": None, "output": None}


def _total(values):
    """Sum token counts; if any call is missing its count the total is unknown (None)."""
    if not values or any(v is None for v in values):
        return None
    return sum(values)


def _execute_tool(spec, args):
    """Run a tool. An exception becomes a structured error observation."""
    start = time.perf_counter()
    exception = None
    try:
        result = spec.handler(**args)
        if not isinstance(result, dict):
            raise TypeError(f"tool returned {type(result).__name__}, expected a dict")
        json.dumps(result)          # must be JSON-serialisable
    except Exception as exc:        # noqa: BLE001 - any tool failure is reported, not raised
        exception = type(exc).__name__
        result = {"ok": False, "error": {"type": exception, "message": str(exc) or exception}}
    return result, _ms(start), exception


def observation_message(call_id: str, tool: str, result: dict) -> dict:
    payload = {"call_id": call_id, "tool": tool, "result": result}
    return {"role": "user", "content": OBSERVATION_PREFIX + json.dumps(payload, ensure_ascii=False)}


def parse_observation(content: str) -> dict:
    """Inverse of observation_message (used by tests and show_run.py)."""
    if not content.startswith(OBSERVATION_PREFIX):
        raise ValueError("not an observation message")
    return json.loads(content[len(OBSERVATION_PREFIX):])


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------

def run_agent(*, model, registry: ToolRegistry, prompt: str, task_id: str, run_id: str | None = None,
              max_steps: int = DEFAULT_MAX_STEPS, system_prompt: str | None = None,
              final_validator=default_final_validator) -> dict:
    """Run one attempt and return its run record (see README for every field)."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be an integer >= 1")
    run_id = run_id or f"{task_id}-{uuid.uuid4().hex[:8]}"
    if system_prompt is None:
        system_prompt = build_system_prompt(registry, max_steps)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}]

    trace, usages = [], []
    steps = tool_calls = 0
    final_answer = error = None
    started = time.perf_counter()

    while steps < max_steps:
        steps += 1                                   # every model request is one step
        entry = {"step": steps, "reply": None, "usage": None, "model_ms": None, "decision": None}
        trace.append(entry)

        request_start = time.perf_counter()
        try:
            raw = model(copy.deepcopy(messages))
        except Exception as exc:                     # noqa: BLE001 - model failure is a handled outcome
            entry.update(model_ms=_ms(request_start), decision="model_error",
                         error=f"{type(exc).__name__}: {exc}")
            status, error = "model_error", entry["error"]
            break
        entry["model_ms"] = _ms(request_start)

        text, usage = _split_reply(raw)
        usages.append(usage)
        entry["reply"] = text if isinstance(text, str) else repr(text)
        entry["usage"] = usage

        try:
            parsed = parse_reply(text, registry, final_validator)
        except MalformedReply as exc:
            entry.update(decision="malformed", error=str(exc))
            status, error = "malformed_reply", str(exc)
            break

        if parsed["kind"] == "final":
            entry["decision"] = "final"
            status, final_answer = "completed", parsed["final"]
            break

        # ---- valid tool request: execute and feed the observation back ----
        tool_calls += 1
        call_id = f"c{tool_calls}"
        result, tool_ms, exception = _execute_tool(parsed["spec"], parsed["args"])
        entry.update(decision="tool_call",
                     call={"id": call_id, "tool": parsed["tool"], "args": parsed["args"]},
                     observation=result, tool_ms=tool_ms, exception=exception)
        messages.append({"role": "assistant", "content": text})
        messages.append(observation_message(call_id, parsed["tool"], result))
    else:
        status = "step_limit"                        # loop ended without a final answer

    wall_clock_ms = _ms(started)
    tokens_in = _total([u["input"] for u in usages])
    tokens_out = _total([u["output"] for u in usages])
    return {
        "task_id": task_id,
        "run_id": run_id,
        "status": status,
        "final_answer": final_answer,
        "error": error,
        "steps": steps,
        "tool_calls": tool_calls,
        "tokens": {"input": tokens_in, "output": tokens_out},
        "cost_usd": cost_usd(tokens_in, tokens_out),
        "wall_clock_ms": wall_clock_ms,
        "max_steps": max_steps,
        "model": getattr(model, "name", None),
        "trace": trace,
    }


# --------------------------------------------------------------------------
# Run records (JSONL)
# --------------------------------------------------------------------------

REQUIRED_RECORD_KEYS = ("task_id", "run_id", "status", "final_answer", "steps", "tool_calls",
                        "tokens", "cost_usd", "wall_clock_ms", "trace")


def validate_record(record: dict) -> list[str]:
    """Return a list of problems with a run record (empty list = valid)."""
    problems = [f"missing key {k!r}" for k in REQUIRED_RECORD_KEYS if k not in record]
    if problems:
        return problems
    if record["status"] not in STATUSES:
        problems.append(f"unknown status {record['status']!r}")
    if not isinstance(record["trace"], list) or len(record["trace"]) != record["steps"]:
        problems.append("trace must have one entry per model step")
    else:
        executed = sum(1 for e in record["trace"] if e.get("decision") == "tool_call")
        if executed != record["tool_calls"]:
            problems.append("tool_calls does not match the trace")
    if record["status"] == "completed" and record["final_answer"] is None:
        problems.append("completed record has no final_answer")
    return problems


def write_record(path, record: dict) -> None:
    """Append one record as one line of JSON."""
    problems = validate_record(record)
    if problems:
        raise ValueError("invalid run record: " + "; ".join(problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def read_records(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_trace(record: dict) -> str:
    """Human-readable replay of one attempt: model decision, then tool observation."""
    lines = [f"{record['run_id']}  task={record['task_id']}  status={record['status']}  "
             f"steps={record['steps']}  tool_calls={record['tool_calls']}  "
             f"{record['wall_clock_ms']} ms"]
    for e in record["trace"]:
        lines.append(f"  step {e['step']}: {e['decision']}")
        if e.get("call"):
            lines.append(f"    call {e['call']['id']}: {e['call']['tool']}({json.dumps(e['call']['args'])})")
            lines.append(f"    observation: {json.dumps(e['observation'], ensure_ascii=False)[:300]}")
        elif e["decision"] == "final":
            lines.append(f"    final: {json.dumps(record['final_answer'], ensure_ascii=False)}")
        elif e.get("error"):
            lines.append(f"    error: {e['error']}")
    return "\n".join(lines)
