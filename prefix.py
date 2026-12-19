"""Cache two complete blocks from the fixed, locally rendered Glimmer template."""

import hashlib
import os
from pathlib import Path

import mlx.core as mx


def get_prefix(engine, ids, cache):
    tok = engine.tok
    public = tok.apply_chat_template(
        [dict(role="user", content="")],
        reasoning_effort="low",
        add_generation_prompt=True,
        tokenize=False,
    )
    prefix = tok.encode(public.split("<|start|>user")[0], add_special_tokens=False)[
        :128
    ]
    if len(prefix) != 128 or ids[:128] != prefix or len(ids) <= 128:
        return [], 0, False
    fingerprint = [mx.__version__, prefix]
    for p in [
        Path("glimmer.gguf"),
        Path("config.json"),
        Path("run.py"),
        Path("race.py"),
        *sorted(Path("mixed").glob("*.safetensors")),
    ]:
        st = p.stat()
        fingerprint.append((p.name, st.st_size, st.st_mtime_ns))
    tag = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
    path = Path("template-cache.safetensors")
    if path.exists():
        w, meta = mx.load(str(path), return_metadata=True)
        if meta.get("tag") == tag:
            for i, c in enumerate(cache):
                c.keys, c.values, c.offset = w[f"k{i}"], w[f"v{i}"], 128
            return [w["features"]], 128, True
    # Build only from the empty-message template. No user tokens are stored.
    parts = [engine.verify(prefix[j : j + 64], cache, True)[1] for j in (0, 64)]
    w = {"features": mx.concatenate(parts, axis=1)}
    for i, c in enumerate(cache):
        w[f"k{i}"], w[f"v{i}"] = c.keys_and_values()
    tmp = Path(f"template-{os.getpid()}.safetensors")
    mx.save_safetensors(str(tmp), w, metadata={"tag": tag})
    tmp.replace(path)
    return parts, 128, False
