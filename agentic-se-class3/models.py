"""Model interface.

The loop only needs a callable:

    model(messages) -> str | {"content": str, "prompt_tokens": int|None, "completion_tokens": int|None}

`messages` is a list of {"role": ..., "content": ...} dicts. This means the same
loop runs with ScriptedModel (tests, no network) and OllamaModel (evaluation).
"""
from __future__ import annotations

import copy
import json
import urllib.error
import urllib.request


class ModelError(RuntimeError):
    """The model could not produce a reply (server down, timeout, bad response)."""


class ScriptExhausted(AssertionError):
    """The loop asked the scripted model for more replies than the test prepared."""


# ---- helpers to write scripted replies -----------------------------------

def reply_tool(name: str, **args) -> str:
    return json.dumps({"tool": name, "args": args})


def reply_final(**fields) -> str:
    return json.dumps({"final": fields})


class ScriptedModel:
    """Returns prepared replies in order and snapshots every request it receives.

    A reply can be:
      - a string (the raw model text),
      - a dict {"content": ..., "prompt_tokens": ..., "completion_tokens": ...},
      - an Exception instance (it is raised, to simulate a model failure).
    """

    name = "scripted"

    def __init__(self, replies):
        self._replies = list(replies)
        self._next = 0
        self.requests: list[list[dict]] = []   # one deep-copied snapshot per model request

    def __call__(self, messages):
        # deepcopy: the loop keeps appending to its conversation, and an earlier
        # snapshot must not change afterwards.
        self.requests.append(copy.deepcopy(messages))
        if self._next >= len(self._replies):
            raise ScriptExhausted(f"model was called {len(self.requests)} times but only "
                                  f"{len(self._replies)} replies were scripted")
        reply = self._replies[self._next]
        self._next += 1
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def remaining(self) -> int:
        """Number of scripted replies that were never requested."""
        return len(self._replies) - self._next


class OllamaModel:
    """Local model served by Ollama (http://localhost:11434). Standard library only."""

    def __init__(self, model="qwen2.5:7b", host="http://localhost:11434", temperature=0.2,
                 seed=42, num_ctx=8192, num_predict=512, timeout=300):
        self.name = model
        self.host = host.rstrip("/")
        self.options = {"temperature": temperature, "seed": seed,
                        "num_ctx": num_ctx, "num_predict": num_predict}
        self.timeout = timeout

    def _post(self, path, body, timeout=None):
        req = urllib.request.Request(self.host + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise ModelError(f"HTTP {exc.code} from Ollama: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ModelError(f"{type(exc).__name__}: {exc}") from exc

    def __call__(self, messages):
        data = self._post("/api/chat", {
            "model": self.name, "messages": messages, "stream": False,
            "format": "json",          # ask Ollama to emit valid JSON only
            "keep_alive": "30m",       # keep the model loaded between attempts
            "options": self.options})
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ModelError(f"unexpected Ollama response: {str(data)[:200]}") from exc
        # Missing counts stay None; they are never replaced by 0.
        return {"content": content,
                "prompt_tokens": data.get("prompt_eval_count"),
                "completion_tokens": data.get("eval_count")}

    # ---- helpers used by evaluate.py -----------------------------------

    @staticmethod
    def check(host, model, timeout=10):
        """Fail fast with a clear message if the server or the model is missing."""
        req = urllib.request.Request(host.rstrip("/") + "/api/tags")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                tags = json.loads(resp.read())
        except Exception as exc:
            raise ModelError(f"cannot reach Ollama at {host} ({exc}). Start it with `ollama serve`.") from exc
        names = [m.get("name", "") for m in tags.get("models", [])]
        wanted = model if ":" in model else model + ":latest"
        if wanted not in names:
            raise ModelError(f"model {model!r} is not installed. Run `ollama pull {model}` first. "
                             f"Installed models: {', '.join(names) or 'none'}")
        return next(m for m in tags["models"] if m.get("name") == wanted)

    def warm_up(self):
        """Load the model into memory so the first real attempt is not slower than the rest."""
        self._post("/api/chat", {"model": self.name, "stream": False, "keep_alive": "30m",
                                 "messages": [{"role": "user", "content": "hi"}],
                                 "options": {"num_predict": 1, "num_ctx": self.options["num_ctx"]}})
