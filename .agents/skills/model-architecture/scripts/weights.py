"""Inspect safetensors headers only. Group repeated layer/expert names by physical layout."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys


def inventory(folder):
    paths = sorted(Path(folder).glob("*.safetensors"))
    if not paths:
        raise ValueError("No safetensors in " + folder)
    rows = Counter()
    names = set()
    total = 0
    for path in paths:
        total += path.stat().st_size
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(path.name)
            header = json.loads(f.read(length))
        end = 0
        entries = [(v["data_offsets"], k, v) for k, v in header.items() if k != "__metadata__"]
        for (start, stop), name, spec in sorted(entries):
            if start != end or stop < start or name in names:
                raise ValueError(name)
            names.add(name)
            end = stop
            pattern = re.sub(r"(?<=\.)\d+(?=\.)", "*", name)
            rows[pattern, spec["dtype"], tuple(spec["shape"]), stop-start] += 1
        if end + length + 8 != path.stat().st_size:
            raise ValueError(path.name)
    return dict(files=len(paths), size=total, tensors=len(names),
                elements=sum(math.prod(k[2])*n for k,n in rows.items()),
                rows=[[*k,n] for k,n in sorted(rows.items())])


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(inventory(arg), separators=(",", ":")))
