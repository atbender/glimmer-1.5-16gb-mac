"""Recompute rates, verify layer selection, and compare the paired quality panel."""

from pathlib import Path
from statistics import mean
from math import exp
import json

folder = Path(__file__).resolve().parent
exl = folder.parents[1] / "exl"


def load(name):
    return json.loads((folder / (name + ".json")).read_text())


def rows(name):
    return [
        json.loads(x) for x in (folder / (name + ".jsonl")).read_text().splitlines()
    ]


def report():
    layers = load("layers")
    keep = sorted(r["layer"] for r in sorted(layers, key=lambda r: -r["score"])[:12])
    assert keep == json.loads((exl / "keep.json").read_text())
    assert {f"e{i:02}.safetensors" for i in range(52) if i not in keep} == {
        x.split()[1] for x in (exl / "OVERLAY.sha256").read_text().splitlines()
    }
    suite = list(json.loads((exl / "suite.json").read_text()))
    hashes = []
    total_s = total_n = 0
    for name in ("canopy13", "repeat13", "packaged13"):
        run = rows(name)
        assert [r["case"] for r in run] == suite and len(run) == 13
        assert all(
            r["finished"] and r["generated"] - 1 == sum(r["committed"]) for r in run
        )
        current = [r["digest"] for r in run]
        assert not hashes or hashes == current
        hashes = current
        n = sum(r["generated"] - 1 for r in run)
        s = sum(r["decode_s"] for r in run)
        print(name, n, f"tokens in {s:.4f}s, {n / s:.3f} tok/s")
        total_s += s
        total_n += n
    print(
        "Combined", total_n, f"tokens in {total_s:.4f}s, {total_n / total_s:.4f} tok/s"
    )
    for length, a, b in zip(
        [512, 2048, 4096, 8192, 16384], rows("context16"), rows("lean16"), strict=True
    ):
        assert (
            a["digest"] == b["digest"]
            and a["prompt_tokens"] == b["prompt_tokens"] == length
        )
        for r in [a, b]:
            assert r["finished"] and json.loads(r["answer"]) == dict(
                phrase="VIOLET-7294", squares=[i * i for i in range(1, 13)]
            )
            assert abs((r["generated"] - 1) / r["decode_s"] - r["tok_s"]) < 0.001
        print(
            length,
            f"bounded draft {b['tok_s']:.2f} tok/s, estimated first token {b['ttft_s']:.1f}s",
        )
    panels = []
    for kind in ["bf", "mix"]:
        data = load(kind + "_scores")
        arc = [r for r in data if r["kind"] == "arc"]
        cont = sorted(
            [r for r in data if r["kind"] != "arc"],
            key=lambda r: (r["kind"], r["name"]),
        )
        assert len(arc) == 100 and len(cont) == 32
        hits = sum(r["logits"].index(max(r["logits"])) == r["gold"] for r in arc)
        ppl = exp(mean(r["nll"] for r in cont))
        grades = load(kind + "_graded")
        print(
            kind,
            f"ARC {hits}/100, perplexity {ppl:.5f}, generation {sum(x['correct'] for x in grades.values())}/{len(grades)}",
        )
        panels.append(cont)
    pairs = list(zip(*panels, strict=True))
    assert all((a["kind"], a["name"]) == (b["kind"], b["name"]) for a, b in pairs)
    matches = [
        x == y for a, b in pairs for x, y in zip(a["top"], b["top"], strict=True)
    ]
    print("Matching top tokens", sum(matches), "/", len(matches))


if __name__ == "__main__":
    report()
