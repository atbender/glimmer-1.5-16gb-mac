import ast
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")


def read(name):
    rows = list(map(json.loads, open(root / (name + ".jsonl"))))
    assert len(rows) == 5 and all(r["finished"] for r in rows)
    assert rows[0]["answer"] == "ORBIT" and rows[1]["answer"] == "323"
    assert "scatter" in rows[2]["answer"].lower()
    assert json.loads(rows[3]["answer"]) == dict(capital="Tokyo")
    # The syntax tree must match the inspected source before executing the function.
    expected = """def unique(xs):
    seen = set()
    result = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result"""
    if ast.dump(ast.parse(rows[4]["answer"])) != ast.dump(ast.parse(expected)):
        raise ValueError("New code solution. Inspect it manually before testing.")
    import random

    rng = random.Random(829)
    ns = {"__builtins__": {"set": set}}
    exec(expected, ns)
    for _ in range(500):
        x = [rng.randint(-10, 10) for i in range(rng.randrange(90))]
        assert ns["unique"](x) == list(dict.fromkeys(x))
    n = sum(r["generated"] - 1 for r in rows)
    elapsed = sum(r["elapsed_s"] for r in rows)
    rate = n / sum(r["decode_s"] for r in rows)
    print(
        name,
        "steps",
        n,
        "tok/s",
        rate,
        "total",
        elapsed,
        "avg committed",
        n / sum(r["passes"] for r in rows),
        "TTFT",
        [r["ttft_s"] for r in rows],
    )
    return rows


base = read("single")
multi = read("multi")
for group in [multi] + ([read("warm")] if (root / "warm.jsonl").exists() else []):
    for a, b in zip(base, group):
        assert a["prompt"] == b["prompt"]
        assert a["digest"] == b["digest"], f"Different token sequence for {a['prompt']}"
        assert sum(b["committed"]) == b["generated"] - 1
        print(
            a["digest"] == b["digest"],
            a["generated"],
            b["generated"],
            a["tok_s"],
            b["tok_s"],
            a["elapsed_s"],
            b["elapsed_s"],
        )
