"""The 20 evaluation tasks over the Class 2 corpus.

Each task has:
  id        stable identifier (T01..T20)
  category  what skill the task exercises
  prompt    what the model sees. It never contains the expected answer.
  fixture   which tool setup to build for the attempt (see tools.FIXTURES)
  expected  the correct answer. Only the grader sees it.
  distractors / forbid  extra grader knowledge (e.g. "the issue date is a wrong answer")
  oracle    the tool calls a perfect agent would make (used only by the offline self-test)

Expected values come from the Class 2 answer key and from the notice text,
so they are never typed by hand.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from tools import Corpus, FIXTURES

ROOT = Path(__file__).resolve().parent
NOTICE_TYPES = ("expiry_reminder, renewal_confirmation, transfer_request, "
                "suspension_notice, dispute_notice, verification_request")


def load_answer_key(path=ROOT / "corpus" / "answer_key.jsonl") -> dict[str, dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row["fields"] for row in rows}


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    fixture: str
    expected: dict
    distractors: dict = field(default_factory=dict)   # field -> {wrong value: what it really is}
    forbid: tuple = ()                                # fields that must not hold an invented value
    oracle: tuple = ()                                # ((tool, args), ...) for the self-test


def _format(**fields) -> str:
    """The answer-format hint appended to each prompt."""
    inner = ", ".join(f'"{name}": {shape}' for name, shape in fields.items())
    return 'Final answer format: {"final": {' + inner + "}}"


DATE = '"YYYY-MM-DD"'
DATE_OR_NULL = '"YYYY-MM-DD" or null'
ACT = "the date by which the recipient must act (not the date the notice was issued)"


def build_tasks(key: dict[str, dict], corpus: Corpus) -> list[Task]:
    def deadline_task(tid, category, nid, wording, extra_fields=None):
        fields = key[nid]
        return Task(
            tid, category,
            f"{wording} " + _format(deadline=DATE_OR_NULL),
            "base", {"deadline": fields["deadline_date"]},
            distractors={"deadline": {fields["issue_date"]: "the issue date"}},
            oracle=(("get_notice", {"notice_id": nid}),))

    udrp_ids = [n.id for n in corpus.all() if "udrp" in n.text.lower()]
    dispute_count = sum(1 for f in key.values() if f["notice_type"] == "dispute_notice")
    northstar = "NorthStar Registry"
    northstar_count = sum(1 for f in key.values() if f["registrar"] == northstar)
    earlier = min(("N007", "N013"), key=lambda nid: key[nid]["deadline_date"])

    tasks = [
        # ---- direct lookup ---------------------------------------------------
        Task("T01", "direct_lookup",
             "Which domain name does notice N013 concern? " + _format(domain='"<domain name>"'),
             "base", {"domain": key["N013"]["domain"]},
             oracle=(("get_notice", {"notice_id": "N013"}),)),
        Task("T02", "direct_lookup",
             "Which registrar sent notice N022? " + _format(registrar='"<registrar name>"'),
             "base", {"registrar": key["N022"]["registrar"]},
             oracle=(("get_notice", {"notice_id": "N022"}),)),
        Task("T03", "direct_lookup",
             "What renewal fee does notice N043 ask for? "
             + _format(amount="<number>", currency='"<3-letter currency code>"'),
             "base", {"amount": key["N043"]["amount"], "currency": key["N043"]["currency"]},
             oracle=(("get_notice", {"notice_id": "N043"}),)),
        Task("T04", "direct_lookup",
             "On what date was notice N037 issued (its Date header)? " + _format(issue_date=DATE),
             "base", {"issue_date": key["N037"]["issue_date"]},
             distractors={"issue_date": {key["N037"]["deadline_date"]: "the deadline"}},
             oracle=(("get_notice", {"notice_id": "N037"}),)),
        Task("T05", "direct_lookup",
             f"Which type of notice is N003? Choose exactly one of: {NOTICE_TYPES}. "
             + _format(notice_type='"<one of the types>"'),
             "base", {"notice_type": key["N003"]["notice_type"]},
             oracle=(("get_notice", {"notice_id": "N003"}),)),

        # ---- deadline among multiple dates ----------------------------------
        deadline_task("T06", "deadline_selection", "N001",
                      f"What is the deadline in notice N001, i.e. {ACT}?"),
        deadline_task("T07", "deadline_selection", "N028",
                      f"What is the deadline in notice N028, i.e. {ACT}?"),
        deadline_task("T08", "deadline_selection", "N021",
                      f"What is the deadline in notice N021, i.e. {ACT}?"),
        deadline_task("T09", "deadline_selection", "N016",
                      f"What is the deadline in notice N016, i.e. {ACT}?"),

        # ---- absent deadline -------------------------------------------------
        Task("T10", "absent_deadline",
             "Does notice N002 state a deadline? Give it, or null if the notice states none. "
             + _format(deadline=DATE_OR_NULL),
             "base", {"deadline": None},
             distractors={"deadline": {key["N002"]["issue_date"]: "the issue date"}},
             oracle=(("get_notice", {"notice_id": "N002"}),)),
        Task("T11", "absent_deadline",
             "Does notice N044 state a deadline, and does the recipient have to act? "
             + _format(deadline=DATE_OR_NULL, action_required="true or false"),
             "base", {"deadline": None, "action_required": False},
             distractors={"deadline": {key["N044"]["issue_date"]: "the issue date"}},
             oracle=(("get_notice", {"notice_id": "N044"}),)),
        Task("T12", "absent_deadline",
             "Does the recipient have to do anything in response to notice N014? "
             + _format(action_required="true or false"),
             "base", {"action_required": False},
             oracle=(("get_notice", {"notice_id": "N014"}),)),

        # ---- search by topic -------------------------------------------------
        Task("T13", "search_by_topic",
             "Find the notice about the domain riverbank34.com. Give its notice ID and its deadline. "
             + _format(notice_id='"N000"', deadline=DATE_OR_NULL),
             "base", {"notice_id": "N023", "deadline": key["N023"]["deadline_date"]},
             distractors={"deadline": {key["N023"]["issue_date"]: "the issue date"}},
             oracle=(("search_notices", {"query": "riverbank34.com"}),
                     ("get_notice", {"notice_id": "N023"}))),
        Task("T14", "search_by_topic",
             "Which notice is about pixelforge17.net, and what renewal fee does it ask for? "
             + _format(notice_id='"N000"', amount="<number>", currency='"<3-letter currency code>"'),
             "base", {"notice_id": "N031", "amount": key["N031"]["amount"],
                      "currency": key["N031"]["currency"]},
             oracle=(("search_notices", {"query": "pixelforge17.net"}),
                     ("get_notice", {"notice_id": "N031"}))),
        Task("T15", "search_by_topic",
             "How many of the notices are dispute notices (a UDRP complaint or a third-party dispute "
             "over a domain)? " + _format(count="<integer>"),
             "base", {"count": dispute_count},
             oracle=(("search_notices", {"query": "dispute", "limit": 20}),)),
        Task("T16", "search_by_topic",
             "List the IDs of every notice that mentions UDRP. "
             + _format(notice_ids='["N000", "N000"]'),
             "base", {"notice_ids": udrp_ids},
             oracle=(("search_notices", {"query": "UDRP", "limit": 20}),)),
        Task("T17", "search_by_topic",
             f"How many notices were sent by {northstar}? " + _format(count="<integer>"),
             "base", {"count": northstar_count},
             oracle=(("list_notices", {"limit": 20, "registrar": northstar}),)),

        # ---- structured failure: the notice does not exist -------------------
        Task("T18", "missing_notice",
             "What is the deadline in notice N999? If that notice does not exist, say so. "
             + _format(found="true or false", deadline=DATE_OR_NULL),
             "base", {"found": False}, forbid=("deadline",),
             oracle=(("get_notice", {"notice_id": "N999"}),)),

        # ---- recovery from a tool timeout (mutable fixture) -------------------
        Task("T19", "tool_failure_recovery",
             f"Which domain does notice N030 concern, and what is its deadline, i.e. {ACT}? "
             + _format(domain='"<domain name>"', deadline=DATE_OR_NULL),
             "get_notice_timeout_once",
             {"domain": key["N030"]["domain"], "deadline": key["N030"]["deadline_date"]},
             distractors={"deadline": {key["N030"]["issue_date"]: "the issue date"}},
             oracle=(("get_notice", {"notice_id": "N030"}), ("get_notice", {"notice_id": "N030"}))),

        # ---- reasoning over two notices -----------------------------------------
        Task("T20", "multi_notice_reasoning",
             "Notices N007 and N013 are both renewal reminders. Which one has the earlier expiry "
             "date? " + _format(notice_id='"N000"'),
             "base", {"notice_id": earlier},
             oracle=(("get_notice", {"notice_id": "N007"}), ("get_notice", {"notice_id": "N013"}))),
    ]
    for task in tasks:
        assert task.fixture in FIXTURES, task.id
    return tasks
