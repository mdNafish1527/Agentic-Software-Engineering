"""Evaluate the agent on the local model: 20 tasks x 3 fresh trials = 60 attempts.

    python evaluate.py                     # the one documented command
    python evaluate.py --dry-run           # offline self-test with a scripted oracle (no model needed)

Outputs (in results/, or results_selftest/ for --dry-run):
    runs.jsonl      one JSON line per attempt, including verdict and full trace
    verdicts.csv    one pass/fail row + reason per attempt
    summary.json    metrics in machine-readable form
    summary.md      the short results summary
    config.json     everything needed to reproduce the run
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from pathlib import Path

from graders import grade
from loop import (DEFAULT_MAX_STEPS, SYSTEM_TEMPLATE, build_system_prompt, read_records,
                  run_agent, write_record)
from metrics import compute_summary, render_summary_md
from models import ModelError, OllamaModel, ScriptedModel, reply_final, reply_tool
from tasks import ROOT, build_tasks, load_answer_key
from tools import Corpus, build_registry

DEFAULT_MODEL = "qwen2.5:7b"
FINGERPRINT_KEYS = ("mode", "model", "temperature", "seed", "num_ctx", "num_predict", "max_steps",
                    "trials", "corpus_version", "system_prompt_sha256", "tasks_sha256")


def seed_for(base_seed: int, trial: int, task_index: int) -> int:
    """A different but reproducible seed for every (trial, task)."""
    return base_seed + 1000 * trial + task_index


def oracle_model(task) -> ScriptedModel:
    """A perfect scripted agent for one task (used only by --dry-run and tests)."""
    replies = [reply_tool(name, **args) for name, args in task.oracle]
    replies.append(reply_final(**task.expected))
    return ScriptedModel(replies)


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_config(args, corpus, tasks, model_info) -> dict:
    registry = build_registry(corpus)
    prompt = build_system_prompt(registry, args.max_steps)
    tasks_payload = json.dumps([[t.id, t.prompt, t.fixture] for t in tasks], sort_keys=True)
    return {
        "mode": "dry-run" if args.dry_run else "local-model",
        "model": "oracle-selftest" if args.dry_run else args.model,
        "model_info": model_info,
        "host": None if args.dry_run else args.host,
        "temperature": args.temperature,
        "seed": args.seed,
        "seed_rule": "seed = base_seed + 1000 * trial + task_index (trial starts at 1)",
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "max_steps": args.max_steps,
        "trials": args.trials,
        "n_tasks": len(tasks),
        "corpus_file": "corpus/notices.jsonl",
        "corpus_notices": len(corpus),
        "corpus_version": corpus.version,
        "tools": build_registry(corpus).names(),
        "system_prompt": prompt,
        "system_prompt_sha256": _sha(prompt),
        "system_prompt_template_sha256": _sha(SYSTEM_TEMPLATE),
        "tasks_sha256": _sha(tasks_payload),
        "fresh_state_per_attempt": "new conversation, new tool registry and fixture for every attempt",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "command": "python " + " ".join(["evaluate.py"] + [a for a in sys.argv[1:]]),
    }


def _write_verdicts(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task_id", "trial", "run_id", "verdict", "reason", "status", "steps",
                         "tool_calls", "wall_clock_ms"])
        for r in sorted(records, key=lambda r: (r["task_id"], r["trial"])):
            writer.writerow([r["task_id"], r["trial"], r["run_id"], r["verdict"], r["reason"],
                             r["status"], r["steps"], r["tool_calls"], r["wall_clock_ms"]])


def run_evaluation(args, log=print) -> dict:
    corpus = Corpus.load(args.corpus)
    key = load_answer_key(args.answer_key)
    tasks = build_tasks(key, corpus)
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {t.id for t in tasks}
        if unknown:
            raise SystemExit(f"unknown task id(s): {', '.join(sorted(unknown))}")
        tasks = [t for t in tasks if t.id in wanted]
    index_of = {t.id: i for i, t in enumerate(build_tasks(key, corpus))}

    out = Path(args.out or ("results_selftest" if args.dry_run else "results"))
    out.mkdir(parents=True, exist_ok=True)
    runs_path, config_path = out / "runs.jsonl", out / "config.json"

    done = set()
    if runs_path.exists() and runs_path.stat().st_size > 0:
        if args.restart:
            for name in ("runs.jsonl", "verdicts.csv", "summary.json", "summary.md", "config.json"):
                (out / name).unlink(missing_ok=True)
        elif args.resume:
            done = {(r["task_id"], r["trial"]) for r in read_records(runs_path)}
        else:
            raise SystemExit(f"{runs_path} already has results. Use --resume to continue them or "
                             f"--restart to start over.")

    model_info = None
    if not args.dry_run:
        try:
            model_info = OllamaModel.check(args.host, args.model)
            OllamaModel(args.model, args.host, args.temperature, args.seed,
                        args.num_ctx, args.num_predict).warm_up()
        except ModelError as exc:
            raise SystemExit(f"error: {exc}")

    config = build_config(args, corpus, tasks, model_info)
    if done and config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        changed = [k for k in FINGERPRINT_KEYS if old.get(k) != config.get(k)]
        if changed:
            raise SystemExit("cannot --resume: settings changed since the first run: " + ", ".join(changed))
        config["started_utc"] = old.get("started_utc", config["started_utc"])
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    total = len(tasks) * args.trials
    count = len(done)
    for trial in range(1, args.trials + 1):
        for task in tasks:
            if (task.id, trial) in done:
                continue
            seed = seed_for(args.seed, trial, index_of[task.id])
            if args.dry_run:
                model = oracle_model(task)
            else:
                model = OllamaModel(args.model, args.host, args.temperature, seed,
                                    args.num_ctx, args.num_predict)
            registry = build_registry(corpus, task.fixture)       # fresh fixture every attempt
            record = run_agent(model=model, registry=registry, prompt=task.prompt, task_id=task.id,
                               run_id=f"{task.id}-t{trial}-{uuid.uuid4().hex[:8]}",
                               max_steps=args.max_steps)
            verdict = grade(task, record)
            trace = record.pop("trace")
            record.update(trial=trial, category=task.category, fixture=task.fixture, seed=seed,
                          temperature=args.temperature, corpus_version=corpus.version,
                          verdict=verdict.label, reason=verdict.reason, failure_key=verdict.failure_key,
                          trace=trace)
            write_record(runs_path, record)
            count += 1
            log(f"[{count}/{total}] {task.id} trial {trial}: {verdict.label.upper():4} "
                f"({record['steps']} steps, {record['tool_calls']} tool calls, "
                f"{record['wall_clock_ms'] / 1000:.1f} s) {'' if verdict.passed else verdict.reason}")

    records = read_records(runs_path)
    summary = compute_summary(records, {t.id: t.category for t in tasks})
    _write_verdicts(out / "verdicts.csv", records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_summary_md(summary, config), encoding="utf-8")
    log(f"\nWrote {len(records)} run records to {runs_path}")
    log(f"Summary: {out / 'summary.md'}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default %(default)s)")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--trials", type=int, default=3, help="fresh trials per task (default 3)")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="step cap per attempt")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42, help="base seed")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--num-predict", type=int, default=512, help="max tokens per model reply")
    p.add_argument("--corpus", default=str(ROOT / "corpus" / "notices.jsonl"))
    p.add_argument("--answer-key", default=str(ROOT / "corpus" / "answer_key.jsonl"))
    p.add_argument("--out", help="output folder (default results/, or results_selftest/ with --dry-run)")
    p.add_argument("--only", help="comma-separated task ids, e.g. T01,T05 (for debugging)")
    p.add_argument("--dry-run", action="store_true", help="offline self-test: scripted oracle instead of a model")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    p.add_argument("--restart", action="store_true", help="delete earlier results in the output folder")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_evaluation(parse_args())
