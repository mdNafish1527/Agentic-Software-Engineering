"""Tests for the 20 tasks, the code graders, the metrics and the evaluation pipeline.
All offline.

    python -m unittest -v test_eval
"""
import json
import tempfile
import unittest
from pathlib import Path

from evaluate import oracle_model, parse_args, run_evaluation, seed_for
from graders import FIELD_KINDS, grade
from loop import read_records, run_agent, validate_record
from metrics import compute_summary, percentile
from tasks import ROOT, Task, build_tasks, load_answer_key
from tools import Corpus, build_registry

CORPUS = Corpus.load(ROOT / "corpus" / "notices.jsonl")
KEY = load_answer_key()
TASKS = build_tasks(KEY, CORPUS)
BY_ID = {t.id: t for t in TASKS}


def record(status="completed", answer=None, error=None):
    return {"status": status, "final_answer": answer, "error": error}


class TaskDefinitionTests(unittest.TestCase):

    def test_there_are_20_unique_tasks(self):
        self.assertEqual(len(TASKS), 20)
        self.assertEqual(len({t.id for t in TASKS}), 20)
        self.assertEqual([t.id for t in TASKS], [f"T{i:02d}" for i in range(1, 21)])

    def test_every_task_has_id_prompt_fixture_and_expected(self):
        for t in TASKS:
            self.assertTrue(t.prompt and t.fixture and t.expected, t.id)
            for name in t.expected:
                self.assertIn(name, FIELD_KINDS, f"{t.id}: grader does not know field {name}")

    def test_expected_answers_are_kept_out_of_the_prompt(self):
        def leaks(task):
            text = task.prompt
            for name, value in task.expected.items():
                if isinstance(value, str) and value in text:
                    yield f"{name}={value}"
                if isinstance(value, list):
                    for item in value:
                        if item in text:
                            yield f"{name} contains {item}"
                if isinstance(value, (int, float)) and not isinstance(value, bool) and name == "amount":
                    if str(value) in text:
                        yield f"{name}={value}"
        for t in TASKS:
            found = list(leaks(t))
            # notice ids that the question itself mentions (N007 / N013 in T20) are inputs, not answers
            found = [f for f in found if not (t.id == "T20" and "notice_id" in f)]
            # T05 is multiple choice: every notice type is listed as an option, not only the right one
            found = [f for f in found if not (t.id == "T05" and f.startswith("notice_type"))]
            self.assertEqual(found, [], f"{t.id} leaks its answer: {found}")

    def test_the_task_set_covers_the_required_range(self):
        categories = {t.category for t in TASKS}
        for needed in ("direct_lookup", "search_by_topic", "deadline_selection", "absent_deadline"):
            self.assertIn(needed, categories)
        self.assertTrue(any(t.fixture == "get_notice_timeout_once" for t in TASKS))
        self.assertTrue(any(t.expected.get("deadline", 0) is None for t in TASKS))

    def test_search_tasks_are_answerable_with_the_tools(self):
        registry = build_registry(CORPUS)
        search = registry.get("search_notices").handler
        self.assertEqual(search(query="dispute", limit=20)["total_matches"], BY_ID["T15"].expected["count"])
        udrp = search(query="UDRP", limit=20)
        self.assertEqual(sorted(r["id"] for r in udrp["results"]), sorted(BY_ID["T16"].expected["notice_ids"]))
        listing = registry.get("list_notices").handler(limit=20, registrar="NorthStar Registry")
        self.assertEqual(listing["total"], BY_ID["T17"].expected["count"])

    def test_default_limit_is_too_small_for_the_list_tasks(self):
        # T16 needs the agent to raise `limit`: the default of 5 hides some of the 6 matches
        default = build_registry(CORPUS).get("search_notices").handler(query="UDRP")
        self.assertLess(default["returned"], default["total_matches"])

    def test_seed_rule(self):
        self.assertEqual(seed_for(42, 1, 0), 1042)
        self.assertNotEqual(seed_for(42, 1, 3), seed_for(42, 2, 3))


class GraderTests(unittest.TestCase):

    def test_expected_answer_passes_for_every_task(self):
        for t in TASKS:
            verdict = grade(t, record(answer=dict(t.expected)))
            self.assertTrue(verdict.passed, f"{t.id}: {verdict.reason}")

    def test_issue_date_instead_of_deadline_fails(self):
        task = BY_ID["T06"]                                  # N001: issued 2026-04-25, deadline 2026-06-09
        verdict = grade(task, record(answer={"deadline": "2026-04-25"}))
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.category, "wrong_value")
        self.assertIn("issue date", verdict.reason)

    def test_correct_date_in_the_wrong_format_fails(self):
        verdict = grade(BY_ID["T06"], record(answer={"deadline": "June 09, 2026"}))
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.category, "bad_format")

    def test_absent_deadline_must_be_null(self):
        task = BY_ID["T10"]
        self.assertTrue(grade(task, record(answer={"deadline": None})).passed)
        self.assertFalse(grade(task, record(answer={"deadline": "2026-05-28"})).passed)
        self.assertFalse(grade(task, record(answer={"deadline": "none"})).passed)
        self.assertFalse(grade(task, record(answer={})).passed)

    def test_amount_rules(self):
        task = BY_ID["T03"]                                  # 3865.98 BDT
        self.assertTrue(grade(task, record(answer={"amount": 3865.98, "currency": "BDT"})).passed)
        self.assertTrue(grade(task, record(answer={"amount": "3865.98", "currency": "BDT"})).passed)
        self.assertFalse(grade(task, record(answer={"amount": "3,865.98", "currency": "BDT"})).passed)
        self.assertFalse(grade(task, record(answer={"amount": 3865.0, "currency": "BDT"})).passed)
        self.assertFalse(grade(task, record(answer={"amount": 3865.98, "currency": "USD"})).passed)
        self.assertFalse(grade(task, record(answer={"amount": True, "currency": "BDT"})).passed)

    def test_boolean_must_be_a_real_boolean(self):
        task = BY_ID["T12"]
        self.assertTrue(grade(task, record(answer={"action_required": False})).passed)
        self.assertFalse(grade(task, record(answer={"action_required": "false"})).passed)
        self.assertFalse(grade(task, record(answer={"action_required": True})).passed)

    def test_id_list_compares_as_a_set(self):
        task = BY_ID["T16"]
        ids = list(task.expected["notice_ids"])
        self.assertTrue(grade(task, record(answer={"notice_ids": list(reversed(ids))})).passed)
        missing = grade(task, record(answer={"notice_ids": ids[:-1]}))
        self.assertFalse(missing.passed)
        self.assertIn("missing", missing.reason)
        self.assertFalse(grade(task, record(answer={"notice_ids": ids + ["N001"]})).passed)

    def test_count_accepts_integers_only(self):
        task = BY_ID["T17"]
        n = task.expected["count"]
        self.assertTrue(grade(task, record(answer={"count": n})).passed)
        self.assertTrue(grade(task, record(answer={"count": str(n)})).passed)
        self.assertFalse(grade(task, record(answer={"count": n + 1})).passed)
        self.assertFalse(grade(task, record(answer={"count": True})).passed)

    def test_missing_notice_must_not_invent_a_deadline(self):
        task = BY_ID["T18"]
        self.assertTrue(grade(task, record(answer={"found": False})).passed)
        self.assertTrue(grade(task, record(answer={"found": False, "deadline": None})).passed)
        invented = grade(task, record(answer={"found": False, "deadline": "2026-01-01"}))
        self.assertFalse(invented.passed)
        self.assertEqual(invented.category, "invented_value")
        self.assertFalse(grade(task, record(answer={"found": True, "deadline": "2026-01-01"})).passed)

    def test_non_completed_attempts_fail_with_the_status_as_reason(self):
        for status in ("malformed_reply", "step_limit", "model_error"):
            verdict = grade(BY_ID["T01"], record(status=status, error="boom"))
            self.assertFalse(verdict.passed)
            self.assertEqual(verdict.category, f"status_{status}")

    def test_missing_field(self):
        verdict = grade(BY_ID["T03"], record(answer={"amount": 3865.98}))
        self.assertEqual((verdict.category, verdict.field), ("missing_field", "currency"))

    def test_text_comparison_ignores_case_and_spacing(self):
        task = BY_ID["T01"]
        domain = task.expected["domain"]
        self.assertTrue(grade(task, record(answer={"domain": f"  {domain.upper()} "})).passed)
        self.assertFalse(grade(task, record(answer={"domain": "other.com"})).passed)

    def test_extra_fields_are_ignored(self):
        task = BY_ID["T01"]
        self.assertTrue(grade(task, record(answer={**task.expected, "note": "x"})).passed)


class MetricTests(unittest.TestCase):

    @staticmethod
    def rec(task, trial, passed, ms=100.0, tokens=(None, None), cost=None, status="completed"):
        return {"task_id": task, "trial": trial, "verdict": "pass" if passed else "fail",
                "failure_key": "" if passed else "wrong_value:deadline", "wall_clock_ms": ms,
                "steps": 2, "tool_calls": 1, "status": status,
                "tokens": {"input": tokens[0], "output": tokens[1]}, "cost_usd": cost}

    def test_pass_fail_pass_example_from_the_assignment(self):
        records = ([self.rec("A", 1, True), self.rec("A", 2, False), self.rec("A", 3, True)]   # P F P
                   + [self.rec("B", t, True) for t in (1, 2, 3)]                               # P P P
                   + [self.rec("C", t, False) for t in (1, 2, 3)])                             # F F F
        s = compute_summary(records)
        self.assertEqual(s["trials_per_task"], 3)
        self.assertAlmostEqual(s["metrics"]["pass@3"], 2 / 3, places=4)     # A and B
        self.assertAlmostEqual(s["metrics"]["pass^3"], 1 / 3, places=4)     # only B
        self.assertAlmostEqual(s["metrics"]["per_trial_pass_rate"], 5 / 9, places=4)
        self.assertEqual(s["per_task"]["A"], {"passes": 2, "trials": 3})

    def test_failure_reasons_are_counted(self):
        s = compute_summary([self.rec("A", 1, False), self.rec("A", 2, False), self.rec("A", 3, True)])
        self.assertEqual(s["failure_reasons"], [{"reason": "wrong_value:deadline", "count": 2}])

    def test_percentiles_and_median(self):
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(percentile(list(range(1, 101)), 95), 95.05)
        s = compute_summary([self.rec("A", t, True, ms=ms) for t, ms in ((1, 100.0), (2, 200.0), (3, 900.0))])
        self.assertEqual(s["elapsed_ms"]["median"], 200.0)
        self.assertGreater(s["elapsed_ms"]["p95"], 800)

    def test_cost_is_null_when_no_usage_and_summed_when_known(self):
        none = compute_summary([self.rec("A", 1, True)])
        self.assertIsNone(none["cost_usd"]["total"])
        known = compute_summary([self.rec("A", 1, True, tokens=(10, 5), cost=0.5),
                                 self.rec("A", 2, True, tokens=(10, 5), cost=0.25)])
        self.assertEqual(known["cost_usd"]["total"], 0.75)
        self.assertEqual(known["tokens"]["input_total"], 20)


class PipelineTests(unittest.TestCase):
    """Run the real evaluation pipeline offline with the scripted oracle."""

    def test_oracle_solves_every_task_through_the_real_loop(self):
        for t in TASKS:
            rec = run_agent(model=oracle_model(t), registry=build_registry(CORPUS, t.fixture),
                            prompt=t.prompt, task_id=t.id, max_steps=8)
            self.assertEqual(rec["status"], "completed", t.id)
            self.assertTrue(grade(t, rec).passed, t.id)

    def test_timeout_task_really_exercises_recovery(self):
        t = BY_ID["T19"]
        model = oracle_model(t)
        rec = run_agent(model=model, registry=build_registry(CORPUS, t.fixture), prompt=t.prompt,
                        task_id=t.id)
        self.assertEqual(rec["trace"][0]["exception"], "TimeoutError")
        self.assertIn("TimeoutError", model.requests[1][-1]["content"])

    def test_single_command_produces_60_valid_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--dry-run", "--out", tmp])
            summary = run_evaluation(args, log=lambda *_: None)
            out = Path(tmp)
            records = read_records(out / "runs.jsonl")
            self.assertEqual(len(records), 60)
            self.assertEqual(len({r["run_id"] for r in records}), 60, "run ids must be unique")
            for r in records:
                self.assertEqual(validate_record(r), [])
                self.assertIn(r["verdict"], ("pass", "fail"))
                self.assertTrue(r["reason"])
            per_task = {}
            for r in records:
                per_task.setdefault(r["task_id"], []).append(r["trial"])
            self.assertEqual(len(per_task), 20)
            self.assertTrue(all(sorted(v) == [1, 2, 3] for v in per_task.values()))
            self.assertEqual(summary["n_attempts"], 60)
            for name in ("verdicts.csv", "summary.json", "summary.md", "config.json"):
                self.assertTrue((out / name).exists(), name)
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            for needed in ("model", "system_prompt", "corpus_version", "temperature", "seed",
                           "max_steps", "num_ctx", "tasks_sha256"):
                self.assertIn(needed, config)
            with self.assertRaises(SystemExit):              # refuses to overwrite earlier results
                run_evaluation(parse_args(["--dry-run", "--out", tmp]), log=lambda *_: None)

    def test_resume_skips_finished_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_evaluation(parse_args(["--dry-run", "--out", tmp, "--only", "T01,T02", "--trials", "1"]),
                           log=lambda *_: None)
            lines = []
            run_evaluation(parse_args(["--dry-run", "--out", tmp, "--only", "T01,T02", "--trials", "1",
                                       "--resume"]), log=lines.append)
            self.assertEqual(len(read_records(Path(tmp) / "runs.jsonl")), 2)


if __name__ == "__main__":
    unittest.main()
