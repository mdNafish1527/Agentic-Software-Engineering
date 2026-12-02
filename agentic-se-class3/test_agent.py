"""Tests for the agent loop. They use a scripted model, so no network and no model weights.

    python -m unittest -v test_agent

The three REQUIRED cases are in class RequiredLoopTests:
    test_1_malformed_reply_missing_argument
    test_2_tool_exception_is_forwarded_then_recovered
    test_3_step_cap_stops_before_the_final_reply
"""
import json
import tempfile
import unittest
from pathlib import Path

from ledger import cost_usd
from loop import (MalformedReply, parse_observation, parse_reply, read_records, run_agent,
                  validate_record, write_record)
from models import ModelError, ScriptedModel, reply_final, reply_tool
from tools import Corpus, Param, ToolRegistry, ToolSpec, build_registry

NOTICE_TEXT = "From: Padma Domains Ltd\nDate: April 25, 2026\n\nSubject: demo\n\nDeadline is 2026-06-09."


class FakeLookup:
    """Fake tool handler. Keeps its own list of executions (so tests can see which
    arguments the runtime really used) and can raise on the first `fail_first` calls."""

    def __init__(self, fail_first=0, exc=TimeoutError):
        self.executions = []
        self.fail_first = fail_first
        self.exc = exc

    def __call__(self, notice_id):
        self.executions.append({"notice_id": notice_id})
        if len(self.executions) <= self.fail_first:
            raise self.exc("lookup timed out")
        return {"ok": True, "id": notice_id, "text": NOTICE_TEXT}


def registry_for(handler) -> ToolRegistry:
    spec = ToolSpec(
        name="lookup", description="fake lookup", returns="{...}", handler=handler,
        parameters={"notice_id": Param("string", "notice id", required=True, min_length=1)})
    return ToolRegistry([spec])


class RequiredLoopTests(unittest.TestCase):

    def test_1_malformed_reply_missing_argument(self):
        handler = FakeLookup()
        model = ScriptedModel([reply_tool("lookup"),                      # required argument missing
                               reply_final(deadline="2026-06-09")])       # must never be reached
        record = run_agent(model=model, registry=registry_for(handler), prompt="deadline of N-042?",
                           task_id="t-malformed", max_steps=5)

        self.assertEqual(handler.executions, [], "the handler must never run for an invalid request")
        self.assertEqual(record["status"], "malformed_reply")
        self.assertEqual(record["tool_calls"], 0)
        self.assertEqual(record["steps"], 1)
        self.assertEqual(len(model.requests), 1)
        self.assertIsNone(record["final_answer"])
        self.assertIn("notice_id", record["error"])
        self.assertEqual(validate_record(record), [])

    def test_2_tool_exception_is_forwarded_then_recovered(self):
        handler = FakeLookup(fail_first=1, exc=TimeoutError)
        model = ScriptedModel([reply_tool("lookup", notice_id="N-042"),   # times out
                               reply_tool("lookup", notice_id="N-042"),   # retry succeeds
                               reply_final(deadline="2026-06-09")])
        record = run_agent(model=model, registry=registry_for(handler), prompt="deadline of N-042?",
                           task_id="t-timeout", max_steps=5)

        # Inspect what the model was SHOWN, not only the final status. A fake model can
        # return the right final answer even if the loop forgot to forward a tool result.
        self.assertEqual(len(model.requests), 3)
        second_request_last = model.requests[1][-1]
        self.assertEqual(second_request_last["role"], "user")
        observation = parse_observation(second_request_last["content"])
        self.assertEqual(observation["call_id"], "c1")
        self.assertFalse(observation["result"]["ok"])
        self.assertEqual(observation["result"]["error"]["type"], "TimeoutError")
        self.assertNotIn("2026-06-09", second_request_last["content"])

        third_request_last = model.requests[2][-1]
        observation = parse_observation(third_request_last["content"])
        self.assertEqual(observation["call_id"], "c2")
        self.assertTrue(observation["result"]["ok"])
        self.assertEqual(observation["result"]["text"], NOTICE_TEXT)

        # The earlier snapshot was not changed by later turns (deepcopy in the scripted model).
        self.assertEqual(len(model.requests[0]), 2)
        self.assertEqual(len(model.requests[1]), 4)
        self.assertEqual(len(model.requests[2]), 6)

        self.assertEqual(handler.executions, [{"notice_id": "N-042"}] * 2)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["final_answer"], {"deadline": "2026-06-09"})
        self.assertEqual(record["steps"], 3)
        self.assertEqual(record["tool_calls"], 2)
        self.assertEqual(record["trace"][0]["exception"], "TimeoutError")
        self.assertIsNone(record["trace"][1]["exception"])
        self.assertEqual(validate_record(record), [])

    def test_3_step_cap_stops_before_the_final_reply(self):
        handler = FakeLookup()
        model = ScriptedModel([reply_tool("lookup", notice_id="N-001"),
                               reply_tool("lookup", notice_id="N-002"),
                               reply_final(deadline="2026-06-09")])       # must stay unused
        record = run_agent(model=model, registry=registry_for(handler), prompt="?",
                           task_id="t-cap", max_steps=2)

        self.assertEqual(record["status"], "step_limit")
        self.assertEqual(len(model.requests), 2, "exactly max_steps model requests")
        self.assertEqual(model.remaining, 1, "the final reply must be left unused")
        self.assertEqual(record["steps"], 2)
        self.assertEqual(record["tool_calls"], 2)
        self.assertIsNone(record["final_answer"])
        self.assertEqual(len(handler.executions), 2)
        self.assertEqual(validate_record(record), [])


class TerminalStateTests(unittest.TestCase):

    def run_with(self, replies, **kwargs):
        handler = FakeLookup()
        model = ScriptedModel(replies)
        record = run_agent(model=model, registry=registry_for(handler), prompt="?",
                           task_id="t", max_steps=kwargs.pop("max_steps", 5), **kwargs)
        return record, model, handler

    def test_final_answer_on_first_step(self):
        record, model, handler = self.run_with([reply_final(deadline=None)])
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["steps"], 1)
        self.assertEqual(record["tool_calls"], 0)
        self.assertEqual(record["final_answer"], {"deadline": None})

    def test_final_answer_counts_as_a_step_at_the_cap(self):
        record, _, _ = self.run_with([reply_tool("lookup", notice_id="N-1"), reply_final(a=1)], max_steps=2)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["steps"], 2)

    def test_unknown_tool_is_malformed(self):
        record, _, handler = self.run_with([reply_tool("delete_everything", notice_id="N-1")])
        self.assertEqual(record["status"], "malformed_reply")
        self.assertIn("unknown tool", record["error"])
        self.assertEqual(handler.executions, [])

    def test_wrong_argument_type_is_malformed(self):
        record, _, handler = self.run_with([json.dumps({"tool": "lookup", "args": {"notice_id": 42}})])
        self.assertEqual(record["status"], "malformed_reply")
        self.assertEqual(handler.executions, [])

    def test_unknown_argument_is_malformed(self):
        record, _, handler = self.run_with([reply_tool("lookup", notice_id="N-1", extra="x")])
        self.assertEqual(record["status"], "malformed_reply")
        self.assertIn("unknown argument", record["error"])
        self.assertEqual(handler.executions, [])

    def test_not_json_is_malformed(self):
        record, _, _ = self.run_with(["Sure! The deadline is 2026-06-09."])
        self.assertEqual(record["status"], "malformed_reply")

    def test_final_must_be_an_object(self):
        record, _, _ = self.run_with([json.dumps({"final": "2026-06-09"})])
        self.assertEqual(record["status"], "malformed_reply")

    def test_custom_final_validator(self):
        def needs_deadline(final):
            return None if isinstance(final, dict) and "deadline" in final else "deadline missing"
        record, _, _ = self.run_with([reply_final(other=1)], final_validator=needs_deadline)
        self.assertEqual(record["status"], "malformed_reply")
        self.assertIn("deadline missing", record["error"])

    def test_model_failure_is_a_handled_outcome(self):
        record, _, _ = self.run_with([reply_tool("lookup", notice_id="N-1"), ModelError("server down")])
        self.assertEqual(record["status"], "model_error")
        self.assertEqual(record["steps"], 2)
        self.assertEqual(record["tool_calls"], 1)
        self.assertIn("server down", record["error"])
        self.assertEqual(validate_record(record), [])

    def test_tool_returning_a_non_dict_becomes_an_error_observation(self):
        spec = ToolSpec("bad", "returns a string", {}, "{...}", lambda: "oops")
        model = ScriptedModel([reply_tool("bad"), reply_final(a=1)])
        record = run_agent(model=model, registry=ToolRegistry([spec]), prompt="?", task_id="t")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["trace"][0]["exception"], "TypeError")

    def test_max_steps_must_be_positive(self):
        with self.assertRaises(ValueError):
            run_agent(model=ScriptedModel([]), registry=registry_for(FakeLookup()), prompt="?",
                      task_id="t", max_steps=0)


class ParseReplyTests(unittest.TestCase):
    registry = registry_for(FakeLookup())

    def test_code_fence_is_tolerated(self):
        text = '```json\n{"tool": "lookup", "args": {"notice_id": "N-1"}}\n```'
        self.assertEqual(parse_reply(text, self.registry)["tool"], "lookup")

    def test_thought_key_is_allowed(self):
        text = json.dumps({"thought": "look it up", "tool": "lookup", "args": {"notice_id": "N-1"}})
        self.assertEqual(parse_reply(text, self.registry)["kind"], "tool")

    def test_both_tool_and_final_rejected(self):
        with self.assertRaises(MalformedReply):
            parse_reply(json.dumps({"tool": "lookup", "args": {"notice_id": "N-1"}, "final": {"a": 1}}),
                        self.registry)

    def test_neither_tool_nor_final_rejected(self):
        with self.assertRaises(MalformedReply):
            parse_reply("{}", self.registry)

    def test_non_text_reply_rejected(self):
        with self.assertRaises(MalformedReply):
            parse_reply(None, self.registry)


class RecordTests(unittest.TestCase):

    def test_tokens_and_cost_are_summed(self):
        model = ScriptedModel([
            {"content": reply_tool("lookup", notice_id="N-1"), "prompt_tokens": 100, "completion_tokens": 10},
            {"content": reply_final(a=1), "prompt_tokens": 150, "completion_tokens": 20}])
        record = run_agent(model=model, registry=registry_for(FakeLookup()), prompt="?", task_id="t")
        self.assertEqual(record["tokens"], {"input": 250, "output": 30})
        self.assertEqual(record["cost_usd"], cost_usd(250, 30))
        self.assertGreater(record["cost_usd"], 0)

    def test_unknown_usage_is_null_not_zero(self):
        model = ScriptedModel([reply_tool("lookup", notice_id="N-1"), reply_final(a=1)])   # plain strings
        record = run_agent(model=model, registry=registry_for(FakeLookup()), prompt="?", task_id="t")
        self.assertEqual(record["tokens"], {"input": None, "output": None})
        self.assertIsNone(record["cost_usd"])

    def test_partly_missing_usage_makes_the_total_unknown(self):
        model = ScriptedModel([
            {"content": reply_tool("lookup", notice_id="N-1"), "prompt_tokens": 100, "completion_tokens": 10},
            {"content": reply_final(a=1), "prompt_tokens": None, "completion_tokens": 20}])
        record = run_agent(model=model, registry=registry_for(FakeLookup()), prompt="?", task_id="t")
        self.assertIsNone(record["tokens"]["input"])
        self.assertEqual(record["tokens"]["output"], 30)
        self.assertIsNone(record["cost_usd"])

    def test_wall_clock_and_ids(self):
        record = run_agent(model=ScriptedModel([reply_final(a=1)]), registry=registry_for(FakeLookup()),
                           prompt="?", task_id="t-1", run_id="run-xyz")
        self.assertEqual(record["task_id"], "t-1")
        self.assertEqual(record["run_id"], "run-xyz")
        self.assertGreaterEqual(record["wall_clock_ms"], 0)
        self.assertIsNotNone(record["trace"][0]["model_ms"])

    def test_every_attempt_writes_one_valid_jsonl_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.jsonl"
            scripts = [[reply_final(a=1)],                                   # completed
                       [reply_tool("lookup")],                               # malformed_reply
                       [reply_tool("lookup", notice_id="N-1")] * 2,          # step_limit
                       [ModelError("down")]]                                 # model_error
            for i, script in enumerate(scripts):
                record = run_agent(model=ScriptedModel(script), registry=registry_for(FakeLookup()),
                                   prompt="?", task_id=f"t{i}", max_steps=2)
                write_record(path, record)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            statuses = []
            for line in lines:
                record = json.loads(line)
                self.assertEqual(validate_record(record), [])
                statuses.append(record["status"])
            self.assertEqual(statuses, ["completed", "malformed_reply", "step_limit", "model_error"])
            self.assertEqual(len(read_records(path)), 4)

    def test_write_record_rejects_a_broken_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_record(Path(tmp) / "runs.jsonl", {"task_id": "x"})


CORPUS_PATH = Path(__file__).resolve().parent / "corpus" / "notices.jsonl"


class NoticeToolTests(unittest.TestCase):
    """The real tools over the real Class 2 corpus (offline)."""

    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus.load(CORPUS_PATH)
        cls.registry = build_registry(cls.corpus)

    def call(self, name, **args):
        spec = self.registry.get(name)
        self.assertEqual(spec.validate_args(args), [], args)
        return spec.handler(**args)

    def test_three_tools_registered(self):
        self.assertEqual(self.registry.names(), ["search_notices", "get_notice", "list_notices"])
        self.assertEqual(len(self.corpus), 50)

    def test_get_notice_found(self):
        result = self.call("get_notice", notice_id="N001")
        self.assertTrue(result["ok"])
        self.assertEqual(result["title"], "riverbank41.io is about to expire")
        self.assertIn("June 09, 2026", result["text"])

    def test_get_notice_missing_is_a_structured_error(self):
        result = self.call("get_notice", notice_id="N999")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["type"], "not_found")

    def test_get_notice_is_forgiving_about_case(self):
        self.assertTrue(self.call("get_notice", notice_id=" n001 ")["ok"])

    def test_search_by_domain_finds_exactly_one(self):
        for query, expected in [("riverbank34.com", "N023"), ("pixelforge17.net", "N031")]:
            result = self.call("search_notices", query=query)
            self.assertEqual(result["total_matches"], 1, query)
            self.assertEqual(result["results"][0]["id"], expected)

    def test_search_results_are_bounded_and_report_the_total(self):
        result = self.call("search_notices", query="UDRP", limit=2)
        self.assertEqual(result["returned"], 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["total_matches"], 6)

    def test_search_is_deterministic(self):
        first = self.call("search_notices", query="renewal reminder", limit=20)
        second = self.call("search_notices", query="renewal reminder", limit=20)
        self.assertEqual(first, second)

    def test_search_with_only_stop_words_is_a_structured_error(self):
        result = self.call("search_notices", query="the of")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["type"], "invalid_query")

    def test_search_no_match(self):
        result = self.call("search_notices", query="zzzzqqqq")
        self.assertTrue(result["ok"])
        self.assertEqual((result["total_matches"], result["results"]), (0, []))

    def test_list_notices_is_bounded_and_paged(self):
        page1 = self.call("list_notices", limit=10)
        self.assertEqual((page1["total"], page1["returned"], page1["next_offset"]), (50, 10, 10))
        last = self.call("list_notices", limit=10, offset=45)
        self.assertEqual((last["returned"], last["next_offset"]), (5, None))
        self.assertEqual(last["results"][-1]["id"], "N050")

    def test_list_notices_filters_by_registrar(self):
        result = self.call("list_notices", limit=20, registrar="northstar registry")
        self.assertEqual(result["total"], 6)
        unknown = self.call("list_notices", registrar="Nobody Ltd")
        self.assertFalse(unknown["ok"])
        self.assertIn("NorthStar Registry", unknown["error"]["known_registrars"])

    def test_argument_contracts_reject_bad_input(self):
        search = self.registry.get("search_notices")
        self.assertTrue(search.validate_args({}))                              # query required
        self.assertTrue(search.validate_args({"query": "x", "limit": 0}))      # below minimum
        self.assertTrue(search.validate_args({"query": "x", "limit": 21}))     # above maximum
        self.assertTrue(search.validate_args({"query": "x", "limit": True}))   # bool is not an integer
        self.assertTrue(search.validate_args({"query": "x", "limit": "5"}))    # wrong type
        self.assertTrue(search.validate_args({"query": ""}))                   # empty string
        self.assertTrue(search.validate_args("not a dict"))
        self.assertEqual(search.validate_args({"query": "x", "limit": 5}), [])

    def test_answer_key_is_not_visible_to_the_tools(self):
        everything = json.dumps([self.call("get_notice", notice_id=n.id) for n in self.corpus.all()])
        self.assertNotIn("notice_type", everything)
        self.assertNotIn("deadline_date", everything)

    def test_fault_fixture_times_out_once_then_works(self):
        registry = build_registry(self.corpus, "get_notice_timeout_once")
        spec = registry.get("get_notice")
        with self.assertRaises(TimeoutError):
            spec.handler(notice_id="N001")
        self.assertTrue(spec.handler(notice_id="N001")["ok"])
        # a new registry is a reset fixture
        fresh = build_registry(self.corpus, "get_notice_timeout_once").get("get_notice")
        with self.assertRaises(TimeoutError):
            fresh.handler(notice_id="N001")

    def test_agent_runs_end_to_end_over_the_real_corpus(self):
        model = ScriptedModel([reply_tool("search_notices", query="riverbank34.com"),
                               reply_tool("get_notice", notice_id="N023"),
                               reply_final(notice_id="N023", deadline="2026-04-11")])
        record = run_agent(model=model, registry=build_registry(self.corpus), prompt="?",
                           task_id="demo", max_steps=5)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["tool_calls"], 2)
        search_obs = parse_observation(model.requests[1][-1]["content"])
        self.assertEqual(search_obs["result"]["results"][0]["id"], "N023")
        notice_obs = parse_observation(model.requests[2][-1]["content"])
        self.assertIn("2026-04-11", notice_obs["result"]["text"])


if __name__ == "__main__":
    unittest.main()
