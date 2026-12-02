# Class 3: A three-tool agent over the Class 2 notice corpus

A small Python agent that answers questions about the 50 domain-name notices from Class 2.
It calls three tools in a loop, is tested with a scripted (fake) model, and is evaluated on a
local model with 20 tasks x 3 trials. Standard library only: **nothing to `pip install`**.

| Assignment | What | Where |
|---|---|---|
| 1. Build the agent | loop, three tools, run records (JSONL) | `loop.py`, `tools.py`, `models.py`, `ledger.py` |
| 2. Test with a scripted LM | 3 required tests + extras, no network | `test_agent.py` |
| 3. Evaluate the local model | 20 tasks, code graders, 60 attempts, metrics | `tasks.py`, `graders.py`, `metrics.py`, `evaluate.py`, `test_eval.py` |

## Setup

1. Python 3.10 or newer (`python --version`).
2. For the evaluation only: install [Ollama](https://ollama.com), start it, and pull the model:
   ```
   ollama serve            # skip if the Ollama app is already running
   ollama pull qwen2.5:7b
   ```
   The tests do **not** need Ollama or any model weights.

## Commands

```bash
# Assignment 2: the tests (offline, about 1 second)
python -m unittest -v test_agent          # loop + tools (includes the 3 required tests)
python -m unittest -v test_eval           # tasks, graders, metrics, pipeline
python -m unittest discover -v            # everything (68 tests)

# Assignment 3: ONE command runs all 20 tasks x 3 fresh trials = 60 attempts
python evaluate.py                        # default model: qwen2.5:7b
python evaluate.py --model qwen2.5:3b     # a different local model
python evaluate.py --resume               # continue an interrupted run
python evaluate.py --restart              # throw away old results and start over
python evaluate.py --dry-run              # offline self-test with a scripted oracle (not a model result)

# look at what happened in an attempt
python show_run.py results/runs.jsonl T19
python show_run.py results/runs.jsonl --failed
```

`./run_eval.sh` runs the tests and then the evaluation. If Ollama is not running, or the model has
not been pulled, `evaluate.py` stops immediately with a clear message instead of recording 60 failures.

Outputs of an evaluation run (in `results/`):

| File | Content |
|---|---|
| `runs.jsonl` | 60 lines, one per attempt: status, answer, steps, tokens, cost, time, verdict, full trace |
| `verdicts.csv` | one pass/fail row with a reason per attempt |
| `summary.md` / `summary.json` | metrics, failure reasons, median/p95 time, cost |
| `config.json` | model, model digest, full system prompt, settings, corpus version: everything to reproduce |

## How the agent works

```
        +-------------------------------- loop (max_steps) --------------------------------+
        |  1. ask the model            -> counts as ONE step (also the one that answers)      |
task -> |  2. validate the reply       -> invalid: stop, status = malformed_reply             |
        |  3. run the registered tool  -> exception becomes an error observation              |
        |  4. send OBSERVATION back    -> go to 1                                             |
        +--> valid {"final": {...}} = completed | cap reached = step_limit | model failed = model_error
```

The model must answer with **one JSON object**:

```json
{"tool": "get_notice", "args": {"notice_id": "N001"}}      // call a tool
{"final": {"deadline": "2026-06-09"}}                      // give the answer (a non-empty JSON object)
```

Validation (`loop.parse_reply`) rejects: invalid JSON, extra keys, both or neither of `tool`/`final`,
an unknown tool name, missing/unknown/wrong-type/out-of-range arguments, and a final answer that is
not a non-empty object. The handler is never called for a rejected request.
The model is injected as a callable `model(messages) -> str | {"content", "prompt_tokens", "completion_tokens"}`:
`ScriptedModel` in tests, `OllamaModel` in the evaluation.

The observation message is `OBSERVATION {"call_id": "c1", "tool": "get_notice", "result": {...}}`,
so each result is tied to its call by `call_id`.

### Terminal statuses

| Status | Meaning |
|---|---|
| `completed` | valid final answer received |
| `malformed_reply` | reply failed validation (nothing was executed for it) |
| `step_limit` | `max_steps` model requests were used without a final answer (default cap 8, `--max-steps`) |
| `model_error` | the model call itself failed (server down, timeout) |

## Tool contracts

All tools return a dict. Success: `{"ok": true, ...}`. Failure: `{"ok": false, "error": {"type", "message"}}`.
Unknown or extra arguments are rejected. Results are bounded (`limit` is at most 20).

### `search_notices`: keyword search over notice text

| Argument | Type | Required | Rules |
|---|---|---|---|
| `query` | string | yes | 1-200 chars. Lower-cased, stop words removed, each word matched as a substring of the notice text. More matching words rank higher; ties by ID |
| `limit` | integer | no (5) | 1-20 |

Result: `{"ok": true, "query": str, "total_matches": int, "returned": int, "results": [{"id": str, "title": str}]}`.
`total_matches` counts every match even when `results` is cut off at `limit`.
Error: `invalid_query` (only stop words). Exercised by tasks T13-T16.

### `get_notice`: one notice by ID

| Argument | Type | Required | Rules |
|---|---|---|---|
| `notice_id` | string | yes | 1-20 chars, e.g. `"N001"` (case and surrounding spaces are forgiven) |

Result: `{"ok": true, "id": str, "title": str, "text": str}`.
Missing notice: `{"ok": false, "error": {"type": "not_found", "message": str, "notice_id": str}}`.
Exercised by T01-T14, T18-T20.

### `list_notices`: paged listing, optional registrar filter

| Argument | Type | Required | Rules |
|---|---|---|---|
| `limit` | integer | no (10) | 1-20 |
| `offset` | integer | no (0) | >= 0 |
| `registrar` | string | no | exact registrar name (case-insensitive), e.g. `"NorthStar Registry"` |

Result: `{"ok": true, "total": int, "offset": int, "returned": int, "next_offset": int|null, "results": [{"id": str, "title": str}]}`.
`total` counts all notices that pass the filter. Error: `unknown_registrar` (the error lists `known_registrars`).
Exercised by T17.

*About "category":* the corpus file only has notice text. The notice *type* exists only in the Class 2
answer key, which the agent must not see, so the optional filter is the **registrar** (the `From:` line).
A notice's title is its `Subject:` line.

## Run records (`runs.jsonl`)

One JSON object per attempt. A retry inside an attempt stays in the same record; a fresh trial gets its own `run_id`.

| Field | Meaning |
|---|---|
| `task_id`, `run_id` | stable task id; unique id of this attempt (`T19-t1-5e3ba8ee`) |
| `status`, `final_answer` | terminal status; the answer (or `null`) |
| `steps`, `tool_calls` | model requests made; tool executions made |
| `tokens` | `{"input": int\|null, "output": int\|null}` summed over all model calls |
| `cost_usd` | notional cost from the Class 1 prices (0.15 / 0.60 USD per 1M tokens), or `null` |
| `wall_clock_ms` | start of the attempt to its terminal state, including model and tool time |
| `error` | why a malformed/model_error attempt stopped, else `null` |
| `trace` | one entry per model step (below) |
| evaluation only | `trial`, `category`, `fixture`, `seed`, `temperature`, `corpus_version`, `verdict`, `reason`, `failure_key` |

Each `trace` entry: `step`, `reply` (raw model text), `usage`, `model_ms`, `decision`
(`tool_call` / `final` / `malformed` / `model_error`) and, for tool calls, `call` (`id`, `tool`, `args`),
`observation`, `tool_ms`, `exception` (exception class name or `null`).

Example (task T19, `python show_run.py results/runs.jsonl T19`): the first lookup times out, the retry works.

| Model step | Action and observation |
|---|---|
| 1 | model asks for `get_notice(N030)`; the tool raises `TimeoutError`; Python adds an error observation |
| 2 | model requests the notice again; the tool returns the notice text |
| 3 | model returns `{"domain": ..., "deadline": ...}`; validated; status `completed` |

3 model steps, 2 tool executions, one record.

**Token and cost policy.** Ollama reports `prompt_eval_count` and `eval_count` for each call; they are summed
over the attempt. If any call is missing a count, the total is `null` (a partial sum would look complete), and
cost is `null` too. Unknown is **never** replaced by 0. Ollama may report only *uncached* prompt tokens when
it reuses its prompt cache, so input tokens can be an underestimate. A local model is free, so cost is
notional: it only puts runs on the Class 1 price scale.

## Tests (Assignment 2)

`test_agent.py` uses `ScriptedModel`, which returns prepared replies in order and stores a `deepcopy` of every
request. The three required cases (class `RequiredLoopTests`):

1. **Malformed reply**: a tool request with the required argument missing. Asserts the handler never ran,
   status `malformed_reply`, 0 tool calls.
2. **Tool exception**: lookup raises `TimeoutError` once, then works. Asserts `model.requests[1][-1]` carries the
   timeout observation and `model.requests[2][-1]` carries the notice text, plus status `completed`,
   2 tool calls and the exact arguments the runtime used. Because it inspects what the model was *shown*,
   it fails if the loop stops forwarding observations (checked by deleting that line from the loop).
3. **Step cap**: `max_steps=2`, script of two tool requests then a final answer. Asserts `step_limit`,
   exactly 2 model requests, and that the final reply was left unused.

The other tests cover each validation rule, token/cost handling, valid JSONL lines for every terminal status,
the three real tools on the real corpus, and the whole evaluation pipeline run offline.

## Evaluation design (Assignment 3)

**20 tasks** (`tasks.py`), each with a stable ID, prompt, fixture, and expected result. The expected answers
come from the Class 2 answer key and the notice text; they stay out of the prompts (a test checks this).

| Category | Tasks | What it checks |
|---|---|---|
| direct_lookup | T01-T05 | fetch one notice, read a field, convert a date or amount format |
| deadline_selection | T06-T09 | choose the deadline, not the issue date, among two dates |
| absent_deadline | T10-T12 | answer `null` / `false` when the notice states no deadline or no action |
| search_by_topic | T13-T17 | find notices by domain or topic; count; raise `limit`; use a registrar filter |
| missing_notice | T18 | `not_found` for N999; do not invent a deadline |
| tool_failure_recovery | T19 | first `get_notice` raises `TimeoutError`; the agent must retry |
| multi_notice_reasoning | T20 | compare two notices |

**Fixtures.** Every attempt gets a new conversation and a new tool registry. T19 uses a stateful fault
fixture (a call counter), so building it fresh for each attempt is what resets it.

**Graders** (`graders.py`) parse the answer and compare each required field with the expected value.
A trial passes only if the status is `completed`, every required field is present, well-formed
(ISO dates, plain numbers, real booleans) and equal to the expected value, and no invented value appears
where the notice does not exist. A correctly formatted date still fails if it is the issue date instead
of the deadline. Each trial gets a `verdict` and a `reason` in `runs.jsonl` and `verdicts.csv`.

**Metrics** (`metrics.py`), with 20 tasks and k = 3 trials each:

| Metric | Calculation |
|---|---|
| pass@3 | tasks with at least one passing trial / 20 |
| pass^3 | tasks where all 3 trials passed / 20 |
| per-trial pass rate | passing trials / 60 |

A task with Pass, Fail, Pass counts toward pass@3, adds 2 passing trials to the per-trial rate, and does
not count toward pass^3. Timing uses median and p95 (linear interpolation) of `wall_clock_ms`.

**Reproducibility.** Settings: model `qwen2.5:7b`, temperature 0.2, base seed 42, `num_ctx` 8192, `num_predict` 512,
`max_steps` 8, JSON output mode. The seed of attempt (trial t, task index i) is `42 + 1000*t + i`.
`config.json` stores the model digest, the full system prompt (and its hash), a hash of the task list, the corpus
version (`03affa075c3f` = first 12 hex characters of the SHA-256 of `corpus/notices.jsonl`), the Python version and
the git commit. A warm-up request loads the model before the first attempt so load time does not distort timing.
Even with a fixed seed, local models can differ slightly between machines and Ollama versions.

## Results

Run `python evaluate.py` and paste the headline numbers from `results/summary.md` here
(the full summary and `runs.jsonl` are committed in `results/`).

| Metric | Value |
|---|---|
| pass@3 | _fill in after running_ |
| pass^3 | _fill in after running_ |
| per-trial pass rate | _fill in after running_ |
| median / p95 time | _fill in after running_ |

## Limits

- The corpus is small and synthetic, so scores may not carry over to real mail.
- The graders only judge the final answer, not whether the agent got there efficiently.
- Search is simple substring matching with no stemming, so some wording will not match.
- `OllamaModel` talks to a local Ollama server; other servers would need another small adapter in `models.py`.

## Files

```
loop.py          agent loop, reply validation, run records, JSONL helpers
tools.py         the three tools, their contracts, corpus loader, fault fixture
models.py        ScriptedModel (tests) and OllamaModel (evaluation)
ledger.py        notional prices from the Class 1 ledger
tasks.py         the 20 task definitions
graders.py       code graders
metrics.py       pass@k, pass^k, timing, cost, summary text
evaluate.py      the single evaluation command
show_run.py      replay attempts from runs.jsonl
test_agent.py    scripted-model tests (3 required + extras)
test_eval.py     tests for tasks, graders, metrics and the pipeline
corpus/          notices.jsonl (what the agent sees) and answer_key.jsonl (graders only)
results/         evaluation output goes here
```
