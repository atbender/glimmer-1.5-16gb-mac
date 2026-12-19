"""Nested log retrieval requests with correct per-layer windows and rollback."""

import json
import sys
import random
from horizon import (
    engine,
    caches,
    compact_caches,
    encode,
    now,
    Window,
    WINDOW,
    mx,
    create_causal_mask,
)


def validate():
    # Compare a rolling cache with a dense attention mask, including rejection
    # and a branch that is rewound after it crosses a compaction boundary.
    c = Window()
    pos = 0
    for size in [32] * 75 + [8, 8, 8] + [32] * 12 + [1, 8]:
        if pos == 2400:
            c.hold = pos - WINDOW + 1
        x = mx.arange(pos, pos + size).reshape(1, 1, -1, 1)
        k, _ = c.update_and_fetch(x, x)
        origin = max(0, pos - WINDOW + 1)
        assert k.reshape(-1).tolist() == list(range(origin, pos + size))
        dense = create_causal_mask(size, offset=pos, window_size=WINDOW)
        bounded = create_causal_mask(size, offset=pos - origin, window_size=WINDOW)
        assert not dense[:, :origin].any().item() if origin else True
        assert (dense[:, origin:] == bounded).all().item()
        pos += size
        if size == 8:
            c.trim(5)
            pos -= 5
    c.trim(pos - 2400)
    c.hold = None
    x = mx.arange(2400, 2432).reshape(1, 1, -1, 1)
    assert c.update_and_fetch(x, x)[0].reshape(-1).tolist() == list(
        range(2400 - WINDOW + 1, 2432)
    )
    print("rolling KV and mask checks passed", file=sys.stderr)


def prompts(tok, sizes):
    rng = random.Random(40316)
    lead = "Station registry. Each station has a unique access phrase.\nStation Cedar: access phrase VIOLET-7294.\n"
    words = [
        "wind",
        "storm",
        "mist",
        "lake",
        "cloud",
        "forest",
        "river",
        "field",
        "snow",
        "pine",
        "hill",
        "ridge",
    ]
    log = "".join(
        f"Station Z{i}: access phrase {rng.choice(words).upper()}-{rng.randrange(1000, 10000)}. Wind {rng.randrange(50)} knots. Temperature {rng.randrange(-10, 40)} C.\n"
        for i in range(1000)
    )
    end = '\nEnd of registry. What is the access phrase for station Cedar? Return only a JSON object with "phrase" containing that phrase and "squares" containing the squares of integers 1 through 12 inclusive as an array of numbers.'
    shared = encode(tok, lead + log + end)
    for size in sizes:
        # Keep whole records and pad only the last few positions.
        lo, hi = 0, 1000
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            prefix = lead + "\n".join(log.splitlines()[:mid]) + "\nNote: ok"
            if len(encode(tok, prefix + end)) <= size:
                lo = mid
            else:
                hi = mid
        prefix = lead + "\n".join(log.splitlines()[:lo]) + "\nNote: ok"
        n = size - len(encode(tok, prefix + end))
        ids = encode(tok, prefix + " ok" * n + end)
        assert len(ids) == size, (size, len(ids), n)
        boundary = size - 128
        assert shared[:boundary] == ids[:boundary]
        yield boundary, ids


def score(answer):
    try:
        obj = json.loads(answer)
    except ValueError:
        return False, False
    if not isinstance(obj, dict):
        return False, False
    return obj.get("phrase") == "VIOLET-7294", obj.get("squares") == [
        i * i for i in range(1, 13)
    ]


def main():
    build = caches if "--full" in sys.argv else compact_caches
    validate()
    e = engine()
    cache, dc = build()
    seen = 0
    seconds = 0.0
    levels = [512, 2048, 4096, 8192, 16384]
    for boundary, ids in prompts(e.tok, levels):
        while seen < boundary:
            stop = min(seen + 512, boundary)
            start = now()
            e.feed(ids[seen:stop], cache, dc, False)
            seconds += now() - start
            seen = stop
            assert all(c.offset == seen for c in cache + dc)
            print(
                "prefix",
                seen,
                round(seconds, 2),
                round(mx.get_active_memory() / 1e6),
                file=sys.stderr,
            )
        for c in cache:
            if isinstance(c, Window):
                c.hold = max(0, seen - WINDOW + 1)
        result = e.answer(ids[seen:], cache, dc, 320)
        result["suffix_s"] = result["ttft_s"]
        result["ttft_s"] += seconds
        result["elapsed_s"] += seconds
        result["phrase_ok"], result["squares_ok"] = score(result["answer"])
        print(json.dumps(result), flush=True)
        for c in cache + dc:
            c.trim(c.offset - seen)
            if isinstance(c, Window):
                c.hold = None
            assert c.offset == seen
        print(
            "done",
            len(ids),
            round(result["tok_s"], 2),
            result["phrase_ok"],
            result["squares_ok"],
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
