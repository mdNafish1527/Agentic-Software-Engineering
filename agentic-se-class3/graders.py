"""Code graders: parse the final answer and compare each required field with the expected value.

The grader sees the expected result; the model never does. A trial passes only if
  - the attempt ended with status "completed", and
  - every field in task.expected is present, correctly formatted AND equal to the expected value, and
  - no field in task.forbid holds an invented (non-null) value.

A correctly formatted date still fails if it is the wrong date, for example the issue
date given instead of the deadline.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

# How each answer field is parsed and compared.
FIELD_KINDS = {
    "domain": "text", "registrar": "text", "currency": "currency", "notice_type": "text",
    "issue_date": "date", "deadline": "date",
    "amount": "number", "count": "int",
    "notice_id": "id", "notice_ids": "ids",
    "action_required": "bool", "found": "bool",
}
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PLAIN_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str
    category: str          # short machine-readable failure type ("" when passed)
    field: str = ""        # the answer field that failed, if any

    @property
    def label(self) -> str:
        return "pass" if self.passed else "fail"

    @property
    def failure_key(self) -> str:
        """Used to count common failure reasons in the summary."""
        return "" if self.passed else (f"{self.category}:{self.field}" if self.field else self.category)


class _Bad(Exception):
    def __init__(self, category, reason):
        super().__init__(reason)
        self.category, self.reason = category, reason


def _norm_text(value) -> str:
    return " ".join(str(value).split()).casefold()


def _check_field(name, kind, expected, got, distractors):
    """Raise _Bad if `got` is not an acceptable answer for `expected`."""
    if kind == "date":
        if expected is None:
            if got is not None:
                raise _Bad("wrong_value", f"{name}: expected null (not stated) but got {got!r}"
                           + _confusion(got, distractors))
            return
        if got is None:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got null")
        if not isinstance(got, str) or not ISO_DATE.match(got):
            raise _Bad("bad_format", f"{name}: {got!r} is not an ISO date YYYY-MM-DD")
        try:
            datetime.date.fromisoformat(got)
        except ValueError:
            raise _Bad("bad_format", f"{name}: {got!r} is not a real calendar date")
        if got != expected:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}"
                       + _confusion(got, distractors))
        return

    if kind == "number":
        if isinstance(got, bool) or not isinstance(got, (int, float, str)):
            raise _Bad("bad_format", f"{name}: expected a number, got {got!r}")
        if isinstance(got, str):
            if not PLAIN_NUMBER.match(got.strip()):
                raise _Bad("bad_format", f"{name}: {got!r} is not a plain number (no separators or symbols)")
            got = float(got)
        if abs(got - expected) > 0.005:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}")
        return

    if kind == "int":
        if isinstance(got, bool):
            raise _Bad("bad_format", f"{name}: expected an integer, got {got!r}")
        if isinstance(got, str) and got.strip().isdigit():
            got = int(got.strip())
        if isinstance(got, float) and got.is_integer():
            got = int(got)
        if not isinstance(got, int):
            raise _Bad("bad_format", f"{name}: expected an integer, got {got!r}")
        if got != expected:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}")
        return

    if kind == "bool":
        if not isinstance(got, bool):
            raise _Bad("bad_format", f"{name}: expected true/false, got {got!r}")
        if got != expected:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}")
        return

    if kind == "id":
        if not isinstance(got, str):
            raise _Bad("bad_format", f"{name}: expected a notice ID string, got {got!r}")
        if got.strip().upper() != expected:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}")
        return

    if kind == "ids":
        if not isinstance(got, list) or not all(isinstance(x, str) for x in got):
            raise _Bad("bad_format", f"{name}: expected a list of notice ID strings, got {got!r}")
        got_set = {x.strip().upper() for x in got}
        missing, extra = sorted(set(expected) - got_set), sorted(got_set - set(expected))
        if missing or extra:
            raise _Bad("wrong_value", f"{name}: missing {missing or 'none'}, extra {extra or 'none'}")
        return

    if kind == "currency":
        if not isinstance(got, str) or not re.fullmatch(r"[A-Z]{3}", got.strip()):
            raise _Bad("bad_format", f"{name}: {got!r} is not a 3-letter uppercase code")
        if got.strip() != expected:
            raise _Bad("wrong_value", f"{name}: expected {expected} but got {got}")
        return

    # text
    if not isinstance(got, str):
        raise _Bad("bad_format", f"{name}: expected a string, got {got!r}")
    if _norm_text(got) != _norm_text(expected):
        raise _Bad("wrong_value", f"{name}: expected {expected!r} but got {got!r}")


def _confusion(got, distractors) -> str:
    label = (distractors or {}).get(got)
    return f" (that is {label}, not the requested value)" if label else ""


def grade(task, record: dict) -> Verdict:
    """Grade one run record against one task."""
    if record["status"] != "completed":
        return Verdict(False, f"attempt ended with status {record['status']}"
                       + (f": {record['error']}" if record.get("error") else ""),
                       f"status_{record['status']}")
    answer = record["final_answer"]
    if not isinstance(answer, dict):
        return Verdict(False, "final answer is not a JSON object", "not_object")

    for name, expected in task.expected.items():
        if name not in answer:
            return Verdict(False, f"{name}: required field is missing", "missing_field", name)
        try:
            _check_field(name, FIELD_KINDS[name], expected, answer[name],
                         task.distractors.get(name))
        except _Bad as bad:
            return Verdict(False, bad.reason, bad.category, name)

    for name in task.forbid:
        if answer.get(name) is not None:
            return Verdict(False, f"{name}: invented value {answer[name]!r} "
                           "(the notice does not exist)", "invented_value", name)

    return Verdict(True, f"all {len(task.expected)} required field(s) match", "")
