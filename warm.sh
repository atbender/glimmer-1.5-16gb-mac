#!/bin/bash
set -euo pipefail
.venv/bin/python -B race.py --prefix --tokens 384 --size "$1" \
'Respond with just the word ORBIT in uppercase.' \
'What is 17 times 19? Reply with only the number.' \
'Why is the sky blue? Explain in two sentences.' \
'Return only a JSON object where the key is capital and the value is the capital of Japan.' \
'Write a Python function unique(xs) that returns a list of the first occurrence of each integer, in input order. Return only code.' | tee "$2"
