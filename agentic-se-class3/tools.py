"""The three notice tools, their contracts, and the corpus they run over.

Tools
-----
search_notices(query, limit=5)                 keyword search over notice text
get_notice(notice_id)                          full text of one notice
list_notices(limit=10, offset=0, registrar=)   bounded, paged listing

Every tool returns a JSON-serialisable dict:
    success  -> {"ok": true,  ...tool specific fields...}
    failure  -> {"ok": false, "error": {"type": str, "message": str, ...}}

The corpus object only ever reads notices.jsonl. The answer key
(corpus/answer_key.jsonl) is never loaded here, so the agent cannot see it.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------
# Contracts
# --------------------------------------------------------------------------


def _type_ok(value: Any, type_name: str) -> bool:
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    raise ValueError(f"unknown parameter type {type_name!r}")


@dataclass(frozen=True)
class Param:
    """One argument of a tool: name is the key in ToolSpec.parameters."""
    type: str
    description: str
    required: bool = False
    default: Any = None
    minimum: int | None = None
    maximum: int | None = None
    min_length: int | None = None
    max_length: int | None = None

    def check(self, name: str, value: Any) -> list[str]:
        if not _type_ok(value, self.type):
            return [f"argument '{name}' must be of type {self.type}, got {type(value).__name__}"]
        errors = []
        if self.type == "string":
            if self.min_length is not None and len(value) < self.min_length:
                errors.append(f"argument '{name}' must have at least {self.min_length} characters")
            if self.max_length is not None and len(value) > self.max_length:
                errors.append(f"argument '{name}' must have at most {self.max_length} characters")
        if self.type in ("integer", "number"):
            if self.minimum is not None and value < self.minimum:
                errors.append(f"argument '{name}' must be >= {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                errors.append(f"argument '{name}' must be <= {self.maximum}")
        return errors

    def signature(self, name: str) -> str:
        bits = [self.type, "required" if self.required else "optional"]
        if self.minimum is not None or self.maximum is not None:
            bits.append(f"range {self.minimum}-{self.maximum}")
        if not self.required and self.default is not None:
            bits.append(f"default {self.default}")
        return f"{name} ({', '.join(bits)})"


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool: its name, argument contract, result shape and handler."""
    name: str
    description: str
    parameters: dict[str, Param]
    returns: str
    handler: Callable[..., dict]

    def validate_args(self, args: Any) -> list[str]:
        """Return a list of problems (empty list = valid). Never raises."""
        if not isinstance(args, dict):
            return [f"args must be a JSON object, got {type(args).__name__}"]
        errors = []
        for key in args:
            if key not in self.parameters:
                errors.append(f"unknown argument '{key}'")
        for name, param in self.parameters.items():
            if name not in args:
                if param.required:
                    errors.append(f"missing required argument '{name}'")
                continue
            errors.extend(param.check(name, args[name]))
        return errors

    def describe(self) -> str:
        params = "; ".join(p.signature(n) for n, p in self.parameters.items()) or "no arguments"
        lines = [f"- {self.name}", f"    purpose: {self.description}",
                 f"    arguments: {params}"]
        for name, p in self.parameters.items():
            lines.append(f"      {name}: {p.description}")
        lines.append(f"    returns: {self.returns}")
        return "\n".join(lines)


class ToolRegistry:
    """Only tools registered here can ever be dispatched by the loop."""

    def __init__(self, specs=()):
        self._tools: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def describe(self) -> str:
        return "\n".join(spec.describe() for spec in self._tools.values())


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Notice:
    id: str
    title: str       # the "Subject:" line
    registrar: str   # the "From:" line
    text: str        # full notice text


def _header(text: str, name: str) -> str:
    for line in text.splitlines():
        if line.lower().startswith(name.lower() + ":"):
            return line.split(":", 1)[1].strip()
    return ""


class Corpus:
    """The 50 Class 2 notices (id + text). Title and registrar are read from the text."""

    def __init__(self, notices: list[Notice], version: str = "unversioned"):
        self._by_id = {n.id: n for n in notices}
        if len(self._by_id) != len(notices):
            raise ValueError("duplicate notice ids in corpus")
        self.version = version

    @classmethod
    def load(cls, path) -> "Corpus":
        path = Path(path)
        raw = path.read_bytes()
        version = hashlib.sha256(raw).hexdigest()[:12]
        notices = []
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["text"]
            notices.append(Notice(id=row["id"], text=text,
                                  title=_header(text, "Subject") or "(no subject)",
                                  registrar=_header(text, "From")))
        return cls(notices, version)

    def get(self, notice_id: str) -> Notice | None:
        return self._by_id.get(notice_id)

    def all(self) -> list[Notice]:
        return [self._by_id[k] for k in sorted(self._by_id)]

    def registrars(self) -> list[str]:
        return sorted({n.registrar for n in self._by_id.values()})

    def __len__(self) -> int:
        return len(self._by_id)


# --------------------------------------------------------------------------
# Tool implementations
# --------------------------------------------------------------------------

STOPWORDS = {"a", "an", "and", "the", "of", "for", "to", "in", "on", "at", "is", "are", "was",
             "were", "with", "by", "or", "about", "any", "all", "me", "my", "find", "show"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
MAX_LIMIT = 20


def _error(kind: str, message: str, **extra) -> dict:
    return {"ok": False, "error": {"type": kind, "message": message, **extra}}


def _brief(n: Notice) -> dict:
    return {"id": n.id, "title": n.title}


class NoticeTools:
    """Handlers bound to one corpus. Create a fresh instance per attempt."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus

    def search_notices(self, query: str, limit: int = 5) -> dict:
        tokens = [t for t in TOKEN_RE.findall(query.lower()) if t not in STOPWORDS]
        if not tokens:
            return _error("invalid_query", "query has no searchable words after removing stop words")
        scored = []
        for notice in self.corpus.all():
            haystack = f"{notice.id} {notice.text}".lower()
            score = sum(1 for t in set(tokens) if t in haystack)
            if score:
                scored.append((-score, notice.id, notice))
        scored.sort(key=lambda row: (row[0], row[1]))
        shown = [_brief(row[2]) for row in scored[:limit]]
        return {"ok": True, "query": query, "total_matches": len(scored),
                "returned": len(shown), "results": shown}

    def get_notice(self, notice_id: str) -> dict:
        notice = self.corpus.get(notice_id.strip().upper())
        if notice is None:
            return _error("not_found", f"no notice with id {notice_id!r}", notice_id=notice_id)
        return {"ok": True, "id": notice.id, "title": notice.title, "text": notice.text}

    def list_notices(self, limit: int = 10, offset: int = 0, registrar: str | None = None) -> dict:
        items = self.corpus.all()
        if registrar is not None:
            known = self.corpus.registrars()
            match = [r for r in known if r.casefold() == registrar.strip().casefold()]
            if not match:
                return _error("unknown_registrar", f"no registrar named {registrar!r}",
                              known_registrars=known)
            items = [n for n in items if n.registrar == match[0]]
        page = items[offset:offset + limit]
        end = offset + len(page)
        return {"ok": True, "total": len(items), "offset": offset, "returned": len(page),
                "next_offset": end if end < len(items) else None,
                "results": [_brief(n) for n in page]}


def notice_specs(tools: NoticeTools) -> list[ToolSpec]:
    """The three tool contracts. This is the single source of truth for the prompt and the README."""
    return [
        ToolSpec(
            name="search_notices",
            description="Keyword search over the full text of all notices (case-insensitive). "
                        "Words are matched as substrings and notices matching more words rank first.",
            parameters={
                "query": Param("string", "words to look for, e.g. a domain name or a topic",
                               required=True, min_length=1, max_length=200),
                "limit": Param("integer", "maximum number of results to return",
                               default=5, minimum=1, maximum=MAX_LIMIT),
            },
            returns='{"ok": true, "query": str, "total_matches": int, "returned": int, '
                    '"results": [{"id": str, "title": str}, ...]}  (results are cut off at limit; '
                    'total_matches tells you how many notices matched in all)',
            handler=tools.search_notices),
        ToolSpec(
            name="get_notice",
            description="Fetch the full text of one notice by its ID.",
            parameters={
                "notice_id": Param("string", 'notice ID such as "N001"',
                                   required=True, min_length=1, max_length=20),
            },
            returns='{"ok": true, "id": str, "title": str, "text": str}  or, if the ID does not '
                    'exist, {"ok": false, "error": {"type": "not_found", "message": str}}',
            handler=tools.get_notice),
        ToolSpec(
            name="list_notices",
            description="List notice IDs and titles in ID order, a page at a time. "
                        "Can be filtered to one registrar (the sender in the From: line).",
            parameters={
                "limit": Param("integer", "page size", default=10, minimum=1, maximum=MAX_LIMIT),
                "offset": Param("integer", "how many notices to skip", default=0, minimum=0),
                "registrar": Param("string", 'optional exact registrar name, e.g. "Padma Domains Ltd"',
                                   min_length=1, max_length=100),
            },
            returns='{"ok": true, "total": int, "offset": int, "returned": int, '
                    '"next_offset": int|null, "results": [{"id": str, "title": str}, ...]}  '
                    '(total counts all notices that pass the filter); unknown registrar gives '
                    '{"ok": false, "error": {"type": "unknown_registrar", "known_registrars": [...]}}',
            handler=tools.list_notices),
    ]


# --------------------------------------------------------------------------
# Fixtures: build a FRESH registry for every attempt
# --------------------------------------------------------------------------

FIXTURES = ("base", "get_notice_timeout_once")


class TimeoutOnce:
    """Fault injection: the first call raises TimeoutError, later calls work.

    It carries state (a call counter), so it is a *mutable fixture*. Evaluation
    builds a new one for every attempt, which is how the fixture is reset.
    """

    def __init__(self, handler: Callable[..., dict]):
        self.handler = handler
        self.calls = 0

    def __call__(self, **kwargs) -> dict:
        self.calls += 1
        if self.calls == 1:
            raise TimeoutError("get_notice timed out after 5 s")
        return self.handler(**kwargs)


def build_registry(corpus: Corpus, fixture: str = "base") -> ToolRegistry:
    if fixture not in FIXTURES:
        raise ValueError(f"unknown fixture {fixture!r}; choose from {FIXTURES}")
    specs = notice_specs(NoticeTools(corpus))
    if fixture == "get_notice_timeout_once":
        specs = [ToolSpec(s.name, s.description, s.parameters, s.returns, TimeoutOnce(s.handler))
                 if s.name == "get_notice" else s for s in specs]
    return ToolRegistry(specs)
