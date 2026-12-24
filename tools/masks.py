"""Render logical Attention support. Rows are actual queries, columns are key groups."""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets" / "masks"


def matrix(name, title, note, keys, queries, pattern):
    cols, rows = keys.split(), queries.split()
    cells = pattern.split()
    assert len(rows) == len(cells) and all(len(line) == len(cols) for line in cells), name
    dx, dy = 266 / len(cols), min(38, 154 / len(rows))
    top = 89 + (154 - dy * len(rows)) / 2
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 352 260" role="img">',
           f'<title>{escape(title)}</title>',
           '<rect width="352" height="260" rx="12" fill="#f6f9fe"/>',
           '<g font-family="Arial, sans-serif" fill="#183455" text-anchor="middle">']

    def label(x, y, text, size=13, anchor="middle", color="#183455"):
        svg.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="600" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(text)}</text>')

    label(16, 25, title, 16, "start")
    label(16, 46, note, 12, "start", "#496382")
    label(39, top - 10, "Q ↓  K →", 11)
    for j, key in enumerate(cols):
        label(70 + dx * (j + .5), top - 10, key)
    for i, (query, line) in enumerate(zip(rows, cells)):
        y = top + i * dy
        label(39, y + dy / 2 + 4, query)
        for j, mark in enumerate(line):
            x = 70 + j * dx
            color = {"1": "#2364b6", "0": "#e0e7f0", "x": "#ffdfad", "c": "#e0e7f0"}[mark]
            svg.append(f'<rect x="{x:g}" y="{y:g}" width="{dx-2:g}" height="{dy-2:g}" rx="3" fill="{color}"/>')
            if mark == "c":
                svg.append(f'<path d="M{x:g} {y:g}v{dy-2:g}h{dx-2:g}Z" fill="#2364b6"/>')
            elif mark == "x":
                label(x + dx / 2, y + dy / 2 + 4, "×", 15, color="#824a0a")
    return name, "\n".join(svg + ["</g></svg>", ""])


def charts():
    yield matrix("hy-text", "AR · Text Prefill", "Q × K = P × P", "P1 P2 P3 P4", "P1 P2 P3 P4", "1000 1100 1110 1111")
    yield matrix("hy-ref", "AR · Multimodal Prefill", "R1–R3 · one reference span", "P R1 R2 R3 Z", "P R1 R2 R3 Z", "10000 11110 11110 11110 11111")
    yield matrix("hy-decode", "AR · Decode", "Q × K = 1 × (L + 1)", "P R Z Past Yt", "Yt", "11111")
    keys = "P1 P2 t g r I1 I2"
    support = ["c000000", "1c00000", "1110000", "1111000", "1111100", "1111111", "1111111"]
    for tag, title, cached, skip in [("cold", "DiT · Cold start", 0, 0),
                                     ("partial", "DiT · AR prefix hit", 96, 1),
                                     ("full", "DiT · Full prefix hit", 128, 2)]:
        yield matrix("hy-" + tag, title, f"Q × K = {4227-cached} × 4227    /    Pkv = {cached}", keys,
                     " ".join(keys.split()[skip:]), " ".join(support[skip:]))
    yield matrix("vi-prefill", "Avatar Pro · PortraitPrefill", "t = 0    /    V = 576    A = 8    Text = T", "V A Text", "V A Text", "111 011 001")
    yield matrix("vi-body", "Avatar Pro · First Chunk", "V = 1728    A = 25    /    Hv = 576    Ha = 8", "Hv Ha V A Text", "V A", "11111 01011")
    yield matrix("vi-next", "Avatar Pro · Subsequent Chunk", "C2    /    Hv = 2304    Ha = 33", "Hv Ha V A Text", "V A", "11111 01011")
    yield matrix("vi-window", "Avatar Pro · Sliding window", "C8    /    Sink = Portrait + C1", "Sink C2 C3 C4 C5 C6 C7 C8", "V", "1x111111")
    yield matrix("vi-static", "Editing Pro · Static Prefill", "R = Reference    /    Text = T", "R Text", "R Text", "11 01")
    for chunk, hist in [("First", False), ("Subsequent", True)]:
        for t, first in [("1", True), ("0.75", False)]:
            yield matrix("vi-" + chunk.lower() + ("-a" if first else "-b"), f"Editing Pro · {chunk} Chunk",
                         f"t = {t}    /    " + ("Source projection" if first else "Source KV reuse"),
                         ("H " if hist else "") + "Y S R Text", "Y S" if first else "Y",
                         ("1" if hist else "") + "1111" + ((" 00100" if hist else " 0100") if first else ""))
    yield matrix("vi-mini-cond", "Avatar Mini · Conditions", "R = Reference    /    Ha = Audio history", "R Ha A Text", "R A Text", "1000 0111 0001")
    yield matrix("vi-mini-video", "Avatar Mini · Video", "Hv = Video history", "R Hv V A Text", "V", "11111")
    yield matrix("vi-joint", "Avatar · Refiner", "Q × K = (Sv + Ad) × (Sv + Ad)", "Video Audio", "Video Audio", "11 11")
    yield matrix("vi-video", "Editing · Refiner", "Q × K = Sv × Sv", "Video", "Video", "1")
    yield matrix("mg-cfg", "DiT · Packed CFG", "Q × K = 29364 × 29364    /    logical", "V+ A+ T+ V− A− T−", "V+ A+ T+ V− A− T−", "111000 111000 111000 000111 000111 000111")
    yield matrix("mg-local", "DiT · One CFG branch", "S+ = 14714    /    S− = 14650", "V A T", "V A T", "111 111 111")
    chunks = "C1 C2 C3 C4 C5 C6 C7"
    yield matrix("lb-time", "AR · Chunk history", "1 cell = 4680 × 4680    /    3 latent frames", chunks, chunks,
                 "1000000 1100000 1110000 1111000 1111100 1111110 111x111")
    yield matrix("lb-probe", "DiT · C7 Self-Attention", "4 DMD probes + Clean KV    /    K = 28080", "C1 C2 C3 C5 C6 C7", "F19 F20 F21", "111111 111111 111111")
    yield matrix("lb-cross", "DiT · Cross-Attention", "Q × K = 4680 × T", "Text", "F19 F20 F21", "1 1 1")


def render(check=False):
    if not check:
        ROOT.mkdir(exist_ok=True)
    for name, svg in charts():
        path = ROOT / (name + ".svg")
        if check:
            assert path.read_text(encoding="utf8") == svg, f"Run python tools/masks.py for {name}"
        else:
            path.write_text(svg, encoding="utf8")


if __name__ == "__main__":
    render()
