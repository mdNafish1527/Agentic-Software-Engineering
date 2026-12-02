"""Replay attempts from a runs.jsonl file, step by step (useful for failure analysis).

    python show_run.py results/runs.jsonl T19            # every attempt of task T19
    python show_run.py results/runs.jsonl T19-t1-ab12cd  # one attempt by run id
    python show_run.py results/runs.jsonl --failed       # every failing attempt
"""
import sys

from loop import format_trace, read_records


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 1
    path, selector = argv[1], argv[2]
    shown = 0
    for rec in read_records(path):
        if selector == "--failed":
            keep = rec.get("verdict") == "fail"
        else:
            keep = rec["task_id"] == selector or rec["run_id"] == selector
        if keep:
            print(format_trace(rec))
            if "verdict" in rec:
                print(f"  verdict: {rec['verdict']} - {rec['reason']}")
            print()
            shown += 1
    if not shown:
        print("no matching attempts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
