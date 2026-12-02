#!/bin/sh
# Run the tests, then the full evaluation (20 tasks x 3 trials = 60 attempts).
# Extra arguments are passed to evaluate.py, e.g.  ./run_eval.sh --model qwen2.5:3b
set -e
cd "$(dirname "$0")"
python3 -m unittest discover
python3 evaluate.py "$@"
