"""Compare the two reviewed programs against an independent discrete coverage oracle."""

import hashlib
import random
import json
from pathlib import Path

folder = Path(__file__).resolve().parent


def cases():
    rng = random.Random(20261219)
    yield from (
        [],
        [(2, 2)],
        [(1, 4), (4, 9)],
        [(1, 8), (2, 4)],
        [(2, 4), (-1, 1)],
        [(5, 3)],
    )
    for i in range(994):
        x = [
            tuple(sorted((rng.randrange(-50, 51), rng.randrange(-50, 51))))
            for _ in range(rng.randrange(1, 21))
        ]
        if i % 5 == 0:
            x.append((9, -9))
        rng.shuffle(x)
        yield x


def oracle(xs):
    if any(a > b for a, b in xs):
        return None
    covered = {p for a, b in xs for p in range(a, b)}
    starts = sorted(x for x in covered if x - 1 not in covered)
    ends = sorted(x + 1 for x in covered if x + 1 not in covered)
    return list(zip(starts, ends))


def check(path, expected):
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != expected:
        raise ValueError("Unreviewed file, refusing to execute")
    scope = {"__builtins__": {"sorted": sorted, "ValueError": ValueError}}
    exec(src, scope)
    wins = 0
    for x in cases():
        copy = list(x)
        try:
            result = scope["merge_ranges"](x)
        except ValueError:
            result = None
        wins += result == oracle(copy) and x == copy
    print(path.name, wins, "/ 1000")
    return wins


if __name__ == "__main__":
    check(
        folder.parent.parent / "pi/demo/merge.py",
        "9ec187b6cf4153f89206ad165e1d4b8df8f37011ac01d0c0caeab3a38a141e45",
    )
    assert (
        check(
            folder / "fixed.py",
            "8af7361bb89c5cedcc17095cc1ea25d6fd43c0b702210da20d08d414363626c8",
        )
        == 1000
    )
    assert (
        check(
            folder / "pi-demo.py",
            "25af43847ddb7cf5f5b90c598881a3da2ea2044d371de113f70a58b3c65d63d3",
        )
        == 1000
    )
    assert (
        check(
            folder / "local-demo.py",
            "8af7361bb89c5cedcc17095cc1ea25d6fd43c0b702210da20d08d414363626c8",
        )
        == 1000
    )
    assert json.loads((folder / "triage.json").read_text()) == [
        dict(service="billing", outcome="recovered", error="NET-502"),
        dict(service="search", outcome="rolled_back", error="HTTP-529"),
        dict(service="sync", outcome="healthy", error=None),
    ]
    print("Triage 3/3")
