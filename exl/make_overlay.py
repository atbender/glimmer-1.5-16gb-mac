"""Prepare a fresh custom overlay in its own directory from a CUDA calibration run."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "calibration", type=Path, help="Directory containing the CUDA results"
    )
    parser.add_argument(
        "output", type=Path, help="A new directory. Existing directories are refused"
    )
    args = parser.parse_args()
    keep = json.loads((args.calibration / "keep.json").read_text())
    if (
        len(keep) != 12
        or len(set(keep)) != 12
        or any(type(i) != int or not 0 <= i < 52 for i in keep)
    ):
        parser.error("Invalid layer selection")
    names = [f"e{i:02}.safetensors" for i in range(52) if i not in keep]
    for filename in names:
        if not (args.calibration / filename).is_file():
            parser.error("Missing " + filename)
    args.output.mkdir(exist_ok=False)
    records = []
    for filename in names:
        out = args.output / filename
        source = args.calibration / filename
        fields = {
            f"{proj}.{k}"
            for proj in ("gate", "up")
            for k in ("trellis", "suh", "svh", "mcg")
        }
        with source.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < size <= 1024 * 1024:
                raise ValueError("Invalid header size")
            h = json.loads(stream.read(size))
            if not fields.issubset(h):
                raise ValueError(f"Missing fields in {filename}")
            if set(h) == fields:
                shutil.copyfile(source, out)
            else:
                # Strip the CUDA reference vectors from the inference distribution.
                m = {}
                data = bytearray()
                for k in sorted(fields):
                    a, b = h[k]["data_offsets"]
                    if not 0 <= a < b <= source.stat().st_size - size - 8:
                        raise ValueError("Invalid tensor offsets")
                    stream.seek(8 + size + a)
                    data.extend(stream.read(b - a))
                    m[k] = {**h[k], "data_offsets": [len(data) - (b - a), len(data)]}
                raw = json.dumps(m, separators=(",", ":")).encode()
                raw += b" " * (-len(raw) % 8)
                with out.open("wb") as output:
                    output.write(struct.pack("<Q", len(raw)))
                    output.write(raw)
                    output.write(data)
        with out.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        records.append(f"{digest}  {filename}\n")
    (args.output / "OVERLAY.sha256").write_text("".join(records))
    (args.output / "keep.json").write_text(json.dumps(sorted(keep)))
    print(f"Prepared {len(names)} layers in {args.output}")


if __name__ == "__main__":
    main()
