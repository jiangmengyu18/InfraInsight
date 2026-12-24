"""Draw token-level logical Q × K examples in the order supplied to attention."""
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets" / "masks"
COLORS = dict(video="#176ac1", audio="#047961", text="#8451b3", ref="#a25412",
              aux="#52627b", source="#a94161")
STEP = 16
LEFT = 92


@dataclass(frozen=True)
class Group:
    tag: str
    count: int
    kind: str = "video"
    frame: int = 0


def tokens(groups):
    return [(g.tag, i) for g in groups for i in range(1, g.count + 1)]


@dataclass
class Call:
    label: str
    real: str
    q: list
    k: list
    rule: str = "dense"

    def support(self):
        rows, cols = tokens(self.q), tokens(self.k)
        assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert self.rule in ("dense", "prefix", "cfg", "timeline")

        def cell(q, k):
            if self.rule == "prefix":
                full = {"VAE", "s", "ViT", "Image"}
                return int(cols.index(k) <= cols.index(q) or
                           (q[0] in full and k[0] in full and (q[0] == "Image") == (k[0] == "Image")))
            if self.rule == "cfg":
                return int(q[0][-1] == k[0][-1])
            if self.rule == "timeline":
                i, j = int(q[0][1:]), int(k[0][1:])
                return 2 if 3 < j <= i - 3 else int(j <= i)
            return 1

        return [[cell(q, k) for k in cols] for q in rows]


def matrix(name, title, *calls):
    width = max(490, LEFT + max(len(tokens(c.k)) for c in calls) * STEP + 24)
    height = 45 + sum(94 + len(tokens(c.q)) * STEP for c in calls)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>',
             '<rect width="100%" height="100%" fill="#f8fafd"/>',
             '<g font-family="Arial,sans-serif" font-weight="600" fill="#153456">']

    def label(x, y, text, size=12, anchor="middle", color="#163657"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'fill="{color}">{escape(str(text))}</text>')

    def line(x, y, dx, dy, color, thick=1):
        parts.append(f'<path d="M{x} {y}l{dx} {dy}" stroke="{color}" stroke-width="{thick}"/>')

    def axis(groups, left, top, horizontal):
        pos = 0
        for group in groups:
            length = group.count * STEP
            center = pos + length / 2
            color = COLORS[group.kind]
            if horizontal:
                label(left + center, top - 25, group.tag, 12, color=color)
                line(left + pos + 1, top - 20, length - 3, 0, color, 3)
            else:
                label(left - 29, top + center + 4, group.tag, 12, "end", color)
                line(left - 22, top + pos + 1, 0, length - 3, color, 3)
            for i in range(group.count):
                mid = pos + i * STEP + STEP / 2
                label(left + mid if horizontal else left - 11,
                      top - 5 if horizontal else top + mid + 3, i + 1, 10, color=color)
            pos += length

    label(17, 25, title, 17, "start")
    y = 39
    for call in calls:
        grid = call.support()
        assert all(any(row) for row in grid), name
        nr, nc = len(grid), len(grid[0])
        line(16, y, width - 32, 0, "#cfdeed")
        label(17, y + 19, call.label, 13, "start")
        label(min(width, 490) - 16, y + 19, f"Q × K   {call.real}     /     demo   {nr} × {nc}", 12, "end", "#47627c")
        top = y + 73
        label(48, top - 12, "Q ↓   K →", 12)
        axis(call.k, LEFT, top, True)
        axis(call.q, LEFT, top, False)
        for r, row in enumerate(grid):
            for col, value in enumerate(row):
                x, v = LEFT + STEP * col, top + STEP * r
                color = ("#dfe6ef", "#2467b7", "#ffe2ab")[value]
                parts.append(f'<rect x="{x}" y="{v}" width="{STEP-1}" height="{STEP-1}" rx="2" fill="{color}"/>')
                if value == 2:
                    label(x + 8, v + 12, "×", 12, color="#8c5010")
        for horizontal, groups in ((True, call.k), (False, call.q)):
            pos = 0
            for g in groups:
                for i in range(1, g.count + 1):
                    pos += STEP
                    if i != g.count and not (g.frame and i % g.frame == 0):
                        continue
                    if pos == STEP * (nc if horizontal else nr):
                        continue
                    line(LEFT + (pos if horizontal else 0) - .5, top + (0 if horizontal else pos) - .5,
                         0 if horizontal else STEP * nc, STEP * nr if horizontal else 0,
                         "#ffffff" if i == g.count else "#163657", 3 if i == g.count else 1)
        y = top + nr * STEP + 21
    return name, "\n".join(parts + ["</g></svg>", ""])


def hy():
    text = [Group("Text", 6, "text")]
    yield matrix("hy-text", "AR  /  Text Prefill", Call("Text", "P × P", text, text, "prefix"))
    current = [Group("Y", 1, "text")]
    yield matrix("hy-decode", "AR  /  Decode", Call("Decode", "1 × (L + 1)", current, text + current, "prefix"))
    ref = [Group("P", 3, "text"), *[Group(x, 1, "aux") for x in "burt"],
           Group("VAE", 6, "ref"), Group("s", 1, "ref"), Group("ViT", 4, "ref"),
           Group("e", 1, "aux"), Group("Z", 3, "text")]
    yield matrix("hy-ref", "AR  /  Multimodal Prefill", Call("Prefix LM", "L × L", ref, ref, "prefix"))
    keys = [Group("P1", 6, "text"), Group("P2", 2, "text"), *[Group(x, 1, "aux") for x in "tgr"],
            Group("Image", 16)]
    for tag, title, cached, skip in [("cold", "Cold start", 0, 0), ("partial", "AR prefix hit", 96, 1),
                                     ("full", "Full prefix hit", 128, 2)]:
        yield matrix("hy-" + tag, "DiT  /  " + title,
                     Call(f"Pkv = {cached}", f"{4227-cached} × 4227", keys[skip:], keys, "prefix"))


def avatar():
    text = [Group("T", 2, "text")]

    def video(i):
        return [Group(f"V{i}", 3 if i == 0 else 9, "video", 3)]

    def audio(i):
        return [Group(f"A{i}", 2 if i == 0 else 3, "audio")]

    for i, tag, title in [(0, "prefill", "PortraitPrefill   ·   t = 0"), (1, "body", "C1   ·   Denoise"),
                          (1, "clean", "C1   ·   CleanForward   ·   t = 0"), (2, "next", "C2   ·   Denoise"),
                          (7, "full", "C7   ·   Full history"), (8, "window", "C8   ·   C2 evicted")]:
        history = list(range(min(i, 2))) + list(range(max(2, i - 5), i))
        hv = [g for j in history for g in video(j)]
        ha = [g for j in history for g in audio(j)]
        v, a = video(i), audio(i)
        nv, na = (1728, 25) if i else (576, 8)
        total_v = 576 + min(i, 7) * 1728
        total_a = 8 + min(i, 7) * 25
        calls = [Call("Video", f"{nv} × ({total_v+total_a} + T)", v, hv + ha + v + a + text),
                 Call("Audio", f"{na} × ({total_a} + T)", a, ha + a + text)]
        if not i:
            calls.append(Call("Text", "T × T", text, text))
        yield matrix("vi-" + tag, "Avatar Pro  /  " + title, *calls)
    ref = [Group("R", 3, "ref")]
    yield matrix("vi-reference", "Avatar Pro  /  C2   ·   Optional reference",
                 Call("Video", "1728 × (4090 + R + T)", video(2),
                      video(0) + video(1) + audio(0) + audio(1) + ref + video(2) + audio(2) + text),
                 Call("Ref miss", "R × R", ref, ref))
    yield matrix("vi-mini-cond", "Avatar Mini  /  C2   ·   Conditions",
                 Call("Text miss", "T × T", text, text),
                 Call("Audio", "Na × (Ha + Na + T)", audio(2), audio(0) + audio(1) + audio(2) + text),
                 Call("Reference", "R × R", ref, ref))
    yield matrix("vi-mini-video", "Avatar Mini  /  C2   ·   Video",
                 Call("Video", "Nv × (R + Hv + Nv + Na + T)", video(2),
                      ref + video(0) + video(1) + video(2) + audio(2) + text))


def editing():
    text, ref = [Group("T", 2, "text")], [Group("R", 3, "ref")]
    yield matrix("vi-static", "Editing Pro  /  Static Prefill",
                 Call("Reference", "576 × 704", ref, ref + text), Call("Text", "128 × 128", text, text))
    for i, chunk in [(1, "first"), (2, "subsequent")]:
        hist = [Group("Y1", 3)] if i == 2 else []
        target, source = [Group(f"Y{i}", 3)], [Group(f"S{i}", 3, "source")]
        size = "576 × 2432" if hist else "576 × 1856"
        for suffix, time in (("a", "1"), ("b", "0.75")):
            calls = [Call("Target", size, target, hist + target + source + ref + text)]
            if suffix == "a":
                calls.append(Call("Source", "576 × 576", source, source))
            yield matrix(f"vi-{chunk}-{suffix}", f"Editing Pro  /  C{i}   ·   t = {time}", *calls)
        if i == 2:
            keys = hist + ref + text + target + source
            yield matrix("vi-mini-edit", "Editing Mini  /  C2",
                         Call("Target", size, target, keys), Call("Source miss", "576 × 576", source, source))

    calls = []
    for i in (8, 9):
        history = [Group("Y1", 3)] + [Group(f"Y{j}", 3) for j in range(i-6, i)]
        target = [Group(f"Y{i}", 3)]
        source = [Group(f"S{i}", 3, "source")]
        calls.append(Call(f"C{i} Target", "576 × 5888", target, history + target + source + ref + text))
    yield matrix("vi-edit-window", "Editing Pro  /  Target history", *calls)


def refiner():
    for avatar_mode, tag, title in [(True, "joint", "Avatar"), (False, "video", "Editing")]:
        calls = []
        for i in [1, 2]:
            seq = [Group("Anchor", 6, "ref")] if avatar_mode or i == 2 else []
            seq += [Group(f"V{i}", 18 if avatar_mode else 6, "video", 6)]
            if avatar_mode:
                if i == 2:
                    seq += [Group("Tail", 2, "audio")]
                seq += [Group(f"A{i}", 4, "audio")]
            n = ([9241, 9243] if avatar_mode else [2304, 4608])[i-1]
            calls.append(Call(f"C{i}", f"{n} × {n}", seq, seq))
        yield matrix("vi-" + tag, title + "  /  Refiner", *calls)


def charts():
    yield from hy()
    yield from avatar()
    yield from editing()
    yield from refiner()
    pos, neg = [[Group("V" + sign, 20, "video", 5), Group("A" + sign, 5, "audio"),
                 Group("T" + sign, n, "text")] for sign, n in [("+", 4), ("−", 2)]]
    packed = pos + neg
    yield matrix("mg-cfg", "DiT  /  Packed CFG",
                 Call("CuSeqLens", "29364 × 29364", packed, packed, "cfg"))
    yield matrix("mg-local", "DiT  /  Separate CFG",
                 Call("Positive", "14714 × 14714", pos, pos), Call("Negative", "14650 × 14650", neg, neg))
    image = pos + [Group("F", 1, "aux"), Group("R", 5, "ref")]
    yield matrix("mg-image", "DiT  /  I2VA   ·   Positive",
                 Call("Image condition", "S+ × S+", image, image))
    chunks = [Group(f"C{i}", 6, "video", 2) for i in range(1, 8)]
    yield matrix("lb-time", "AR  /  Chunk timeline",
                 Call("Logical history", "7 × 4680 per axis", chunks, chunks, "timeline"))
    calls = []
    for i in [1, 2, 6, 7]:
        keys = chunks[:i] if i <= 6 else chunks[:3] + chunks[4:]
        calls.append(Call(f"C{i}", f"4680 × {4680 * len(keys)}", [chunks[i-1]], keys))
    yield matrix("lb-probe", "DiT  /  Self-Attention   ·   Probe 1–4 & Clean KV", *calls)
    yield matrix("lb-cross", "DiT  /  Cross-Attention",
                 Call("C7", "4680 × T", [chunks[-1]], [Group("Text", 4, "text")]))


def render(check=False):
    if not check:
        ROOT.mkdir(exist_ok=True)
    expected = set()
    for name, svg in charts():
        assert name not in expected
        expected.add(name)
        path = ROOT / (name + ".svg")
        if check:
            assert path.read_text(encoding="utf8") == svg, f"Run python tools/masks.py for {name}"
        else:
            path.write_text(svg, encoding="utf8")
    if check:
        import re
        reports = ROOT.parents[1] / "reports"
        refs = [key for report in reports.glob("*.html")
                for key in re.findall(r'src="../assets/masks/([a-z0-9-]+)\.svg"', report.read_text(encoding="utf8"))]
        assert set(refs) == expected and len(refs) == len(expected), "Missing or repeated mask"
        assert {p.stem for p in ROOT.glob("*.svg")} == expected, "Stale mask SVG"


if __name__ == "__main__":
    render()
