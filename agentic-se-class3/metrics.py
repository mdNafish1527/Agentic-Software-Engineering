"""Evaluation metrics: pass@k, pass^k, per-trial pass rate, timing, cost, failure reasons.

With k = trials per task (3 in this assignment) and N tasks (20):
  pass@k              = (tasks with at least one passing trial) / N
  pass^k              = (tasks where all k trials passed) / N
  per-trial pass rate = (passing trials) / (all trials)
Example: one task with Pass, Fail, Pass counts toward pass@3, gives 2 successful
trials to the per-trial rate, and counts for nothing in pass^3.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict


def percentile(values, p):
    """Percentile with linear interpolation between ranks (same as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _round(value, digits=1):
    return None if value is None else round(value, digits)


def compute_summary(records: list[dict], categories: dict[str, str] | None = None) -> dict:
    """records: run records that already carry `verdict` ("pass"/"fail"), `reason`, `failure_key`."""
    categories = categories or {}
    by_task = defaultdict(list)
    for record in records:
        by_task[record["task_id"]].append(record["verdict"] == "pass")

    n_tasks = len(by_task)
    k = max((len(v) for v in by_task.values()), default=0)
    any_pass = sum(1 for v in by_task.values() if any(v))
    all_pass = sum(1 for v in by_task.values() if len(v) == k and all(v))
    passed = sum(1 for r in records if r["verdict"] == "pass")
    n = len(records)

    def rate(num, den):
        return round(num / den, 4) if den else None

    per_category = defaultdict(lambda: {"tasks": set(), "trials": 0, "passed": 0})
    for r in records:
        c = per_category[categories.get(r["task_id"], "unknown")]
        c["tasks"].add(r["task_id"])
        c["trials"] += 1
        c["passed"] += r["verdict"] == "pass"

    failures = Counter(r["failure_key"] for r in records if r["verdict"] == "fail")
    times = [r["wall_clock_ms"] for r in records]
    tokens_known = [r for r in records if r["tokens"]["input"] is not None
                    and r["tokens"]["output"] is not None]
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]

    return {
        "n_tasks": n_tasks,
        "trials_per_task": k,
        "n_attempts": n,
        "complete": all(len(v) == k for v in by_task.values()),
        "metrics": {
            f"pass@{k}": rate(any_pass, n_tasks),
            f"pass^{k}": rate(all_pass, n_tasks),
            "per_trial_pass_rate": rate(passed, n),
        },
        "counts": {f"tasks_with_at_least_one_pass": any_pass,
                   f"tasks_with_all_{k}_passing": all_pass,
                   "passing_trials": passed, "failing_trials": n - passed},
        "per_task": {tid: {"passes": sum(v), "trials": len(v)} for tid, v in sorted(by_task.items())},
        "by_category": {name: {"tasks": len(c["tasks"]), "trials": c["trials"],
                               "per_trial_pass_rate": rate(c["passed"], c["trials"])}
                        for name, c in sorted(per_category.items())},
        "failure_reasons": [{"reason": key, "count": count} for key, count in failures.most_common()],
        "status_counts": dict(Counter(r["status"] for r in records)),
        "elapsed_ms": {"median": _round(statistics.median(times)) if times else None,
                       "p95": _round(percentile(times, 95)),
                       "mean": _round(statistics.mean(times)) if times else None,
                       "max": _round(max(times)) if times else None},
        "steps_mean": _round(statistics.mean(r["steps"] for r in records), 2) if records else None,
        "tool_calls_mean": _round(statistics.mean(r["tool_calls"] for r in records), 2) if records else None,
        "tokens": {"attempts_with_usage": len(tokens_known),
                   "input_total": sum(r["tokens"]["input"] for r in tokens_known) if tokens_known else None,
                   "output_total": sum(r["tokens"]["output"] for r in tokens_known) if tokens_known else None},
        "cost_usd": {"attempts_with_cost": len(costs),
                     "total": round(sum(costs), 6) if costs else None,
                     "mean_per_attempt": round(sum(costs) / len(costs), 6) if costs else None,
                     "note": "notional price from the Class 1 ledger; null = usage unavailable"},
    }


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_summary_md(summary: dict, config: dict) -> str:
    k = summary["trials_per_task"]
    m = summary["metrics"]
    cost, tok, el = summary["cost_usd"], summary["tokens"], summary["elapsed_ms"]
    lines = [
        "# Evaluation summary", "",
        f"- Run mode: **{config['mode']}**" + ("  (offline self-test with a scripted oracle, NOT a model result)"
                                              if config["mode"] == "dry-run" else ""),
        f"- Model: `{config['model']}`  |  temperature {config['temperature']}  |  base seed {config['seed']}",
        f"- Corpus: {config['corpus_notices']} notices, version `{config['corpus_version']}`",
        f"- Step cap: {config['max_steps']}  |  tasks: {summary['n_tasks']}  |  trials per task: {k}  |  "
        f"attempts: {summary['n_attempts']}", "",
        "## Metrics", "",
        "| Metric | Value | Meaning |", "|---|---|---|",
        f"| pass@{k} | {_pct(m[f'pass@{k}'])} ({summary['counts']['tasks_with_at_least_one_pass']}/{summary['n_tasks']}) "
        f"| tasks with at least one passing trial |",
        f"| pass^{k} | {_pct(m[f'pass^{k}'])} ({summary['counts'][f'tasks_with_all_{k}_passing']}/{summary['n_tasks']}) "
        f"| tasks where all {k} trials passed |",
        f"| per-trial pass rate | {_pct(m['per_trial_pass_rate'])} "
        f"({summary['counts']['passing_trials']}/{summary['n_attempts']}) | passing trials over all trials |", "",
        "## Time, steps and cost", "",
        f"- Elapsed per attempt: median **{el['median']} ms**, p95 **{el['p95']} ms** (mean {el['mean']} ms, max {el['max']} ms)",
        f"- Mean model steps per attempt: {summary['steps_mean']}; mean tool calls: {summary['tool_calls_mean']}",
        f"- Tokens: input {tok['input_total']}, output {tok['output_total']} "
        f"({tok['attempts_with_usage']}/{summary['n_attempts']} attempts reported usage)",
        f"- Notional cost (Class 1 prices): total {cost['total']} USD, mean {cost['mean_per_attempt']} USD per attempt "
        f"({cost['attempts_with_cost']}/{summary['n_attempts']} attempts had a cost; unknown usage is reported as null, never 0)", "",
        "## Common failure reasons", ""]
    if summary["failure_reasons"]:
        lines += ["| Reason | Count |", "|---|---|"]
        lines += [f"| `{f['reason']}` | {f['count']} |" for f in summary["failure_reasons"]]
    else:
        lines.append("No failing trials.")
    lines += ["", "## Status counts", "",
              ", ".join(f"`{s}`: {c}" for s, c in sorted(summary["status_counts"].items())), "",
              "## By category", "", "| Category | Tasks | Trials | Per-trial pass rate |", "|---|---|---|---|"]
    lines += [f"| {name} | {c['tasks']} | {c['trials']} | {_pct(c['per_trial_pass_rate'])} |"
              for name, c in summary["by_category"].items()]
    lines += ["", "## Per task", "", "| Task | Passes |", "|---|---|"]
    lines += [f"| {tid} | {c['passes']}/{c['trials']} |" for tid, c in summary["per_task"].items()]
    lines += ["", "## Reproduce this run", "", "```", config["command"], "```", "",
              "Full settings are in `config.json`; every attempt is one line in `runs.jsonl`.", ""]
    return "\n".join(lines)
