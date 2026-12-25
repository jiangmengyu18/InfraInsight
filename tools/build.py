"""Build a local index and offline copies of the HTML reports."""
import shutil
import hashlib
import json
import math
import re
from xml.etree import ElementTree
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import masks
import diagrams
import core_weights
from contents import contents

# Check prose and UI labels without rewriting source identifiers or file names.
TERM_ALIASES = re.compile(
    r"(?:首个?|后续|非?末)\s*Chunk|视频帧|[Ll]atent\s*帧|预填充|时间步|精修器?|"
    r"源视频|参考图像?|注意力|主干(?:网络)?|KV KV Cache|KV Cache Cache"
)


def check_terms(text, source):
    match = TERM_ALIASES.search(text)
    if match:
        raise ValueError(f"{source} contains a terminology alias: {match[0]}")


class Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self.desc = ""
        self.inside = False
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "title":
            self.inside = True
        if tag == "meta" and a.get("name") == "description":
            self.desc = a["content"]
        if "id" in a:
            assert a["id"] not in self.ids, a["id"]
            self.ids.add(a["id"])
        if a.get("href", "").startswith("#"):
            self.links.add(a["href"][1:])

    def handle_endtag(self, tag):
        if tag == "title":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.title += data


root = Path(__file__).resolve().parents[1]
assert (root / "assets/diagram-index.js").read_text(encoding="utf8") == diagrams.generate(), "Run python tools/diagrams.py"
masks.render(check=True)
site = root / "_site"
if site.exists():
    shutil.rmtree(site)
(site / "reports").mkdir(parents=True)
shutil.copytree(root / "assets", site / "assets")
for labels in [root / "assets/report.js", root / "tools/diagram-links.json", *sorted((root / "assets/graphs").glob("*.mmd"))]:
    check_terms(labels.read_text(encoding="utf8"), labels)

cards = []
for data in (root / "assets/weights").glob("*.js"):
    if data.name == "explorer.js":
        continue
    content = data.read_text(encoding="utf8").strip()
    groups = json.loads(content.removeprefix("const checkpointGroups = ").removesuffix(";"))
    for group in groups:
        rows = group["rows"]
        assert len(group["indices"]) == len(rows)
        names = set()
        for row, indices in zip(rows, group["indices"]):
            key = row[0]
            assert len(indices or [[]]) == row[4]
            for values in indices or [[]]:
                assert len(values) == key.count("*") and all(type(i) is int and i >= 0 for i in values)
                ids = iter(values)
                names.add(re.sub(r"\*", lambda _: str(next(ids)), key))
        assert len(names) == group["tensors"], group["name"]
        assert sum(row[4] for row in rows) == group["tensors"], group["name"]
        assert 0 < group["size"] - sum(r[3] * r[4] for r in rows) <= group["files"] * 100000008
        for name, dtype, shape, size, count in rows:
            width = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1}.get(dtype)
            if width:
                assert math.prod(shape) * width == size, name
for p in sorted((root / "reports").glob("*.html")):
    meta = Meta()
    html = p.read_text(encoding="utf8")
    check_terms(html, p)
    meta.feed(html)
    assert meta.title and meta.desc and not meta.links - meta.ids, (p, meta.links - meta.ids)
    for asset in re.findall(r'(?:src|href)="(\.\./assets/[^"]+)"', html):
        assert (p.parent / asset).is_file(), asset
    graphs = re.findall(r'<figure data-graph="([a-z0-9-]+)" id="\1">', html)
    assert graphs and len(set(graphs)) == len(graphs), (p, "missing or repeated diagrams")
    assert contents(html) in html, "Run python tools/contents.py"
    headings = set(re.findall(r'<h[34] id="([^"]+)">', html))
    for key in graphs:
        graph_nodes = {link["id"] for link in diagrams.MAP[key]["links"]}
        for link in diagrams.detail_links(key):
            assert link["to"] in headings and link["id"] not in graph_nodes, (key, link)
    captions = re.findall(r'<figcaption><b>图 (\d+)　(.*?)</b>', html)
    assert captions == [(f"{index:02}", diagrams.MAP[key]["title"])
                        for index, key in enumerate(graphs, 1)], p
    diagrams.validate(graphs)
    assert core_weights.refresh(html) == html, "Run python tools/core_weights.py"
    tensor_names = set()
    for key in graphs:
        code = (root / "assets/graphs" / (key + ".mmd")).read_text(encoding="utf8")
        tensor_names.update(name for _, name, _, _ in diagrams.edges(code))
    for label in re.findall(r'<td data-tensor="([^"]+)">', html):
        assert label in tensor_names, (p, "unknown graph tensor", label)
    for label, text in re.findall(r'<td data-tensor="([^"]+)">([^<]+)</td>', html):
        assert text.startswith(label), (p, "tensor label differs from diagram", label, text)
    assert not tensor_names.intersection({"x", "y", "out", "h", "kv", "local", "state", "workspace"}), p
    assert html.index("assets/diagram-index.js") < html.index("assets/report.js")
    roles = {key.split("-", 1)[-1] for key in graphs}
    assert {"series", "overview", "block", "attn"} <= roles, (p, roles)
    chapters = re.findall(r'<section id="([^"]+)"><h2>(\d+)\. ', html)
    order = ["spec", "path", "modules"]
    if any(key == "variants" for key, _ in chapters):
        order.append("variants")
    order.extend(["partition", "refs"])
    assert chapters == [(key, str(i)) for i, key in enumerate(order)], p
    assert re.findall(r'<section id="([^"]+)"', html) == order, p
    assert "符号 shape" in html and "具体 shape" in html, p
    assert html.count('class="legend"') == len(graphs), p
    if "MoE" in html:
        assert "moe" in roles, (p, "missing expert diagram")
    for key in graphs:
        base = root / "assets" / "graphs" / key
        code = base.with_suffix(".mmd").read_text(encoding="utf8")
        svg = base.with_suffix(".svg").read_text(encoding="utf8")
        legend = html.split(f'<figure data-graph="{key}"', 1)[1].split('</figure>', 1)[0]
        for color in ("#087951", "#1d55bf", "#b94b09"):
            assert (f"stroke:{color}" in code) == (f"color:{color}" in legend), (key, color)
        if "stroke:#087951" in code:
            assert "绿色虚线表示状态传递" in legend and "</span><br>" in legend, key
        assert code.startswith("flowchart TD") and "-->" in code, key
        assert svg.startswith("<!-- " + hashlib.sha256(code.encode()).hexdigest() + " -->"), key
        tree = ElementTree.fromstring(svg)
        assert tree.tag.endswith("}svg") and "flowchart-link" in svg, key
        nodes = [n for n in tree.iter() if "node" in n.get("class", "").split()]
        assert len(nodes) >= 2, key
        for node in nodes:
            label = "".join(node.itertext()).strip()
            assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*(?:\s*×\s*\d+)?", label), (
                key, "use a single operator or boundary name without dimensions", label)
        arrows = re.findall(r"-->|-\.->", code)
        labels = re.findall(r'(?:-->|-\.->)\|"([^"]+)"\|', code)
        assert len(arrows) == len(labels), (key, "missing edge annotation")
        for label in labels:
            assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*: \[[^\[\]]+\](?: \([^)]+\))?", label), (key, label)
        rendered = ["".join(n.itertext()) for n in tree.iter() if "edgeLabel" in n.get("class", "").split()]
        compact = lambda rows: sorted("".join(s.split()) for s in rows)
        assert compact(rendered) == compact(labels), (key, "rendered edges differ from Mermaid")
        assert f'src="../assets/graphs/{key}.svg"' in html and f'href="../assets/graphs/{key}.mmd"' in html, key
    assert set(re.findall(r'<section id="([^"]+)"', html)) <= meta.links, p
    assert "<table>" in html and not re.search(r"推理优化|性能数据|时延|实测|吞吐|加速比|耗时|id=\"(?:performance|optimization)\"", html) and 'id="refs"' in html, p
    assert not re.search(r'<(?:script|img|link)\b[^>]*?(?:src|href)="(?:https?:)?//', html), p
    shutil.copy(p, site / "reports")
    cover = next(g for g in graphs if g.endswith("-series"))
    cards.append(f'<a class="card" href="reports/{quote(p.name)}"><small>REPORT {len(cards)+1:02}　/　{len(graphs)} 张架构图</small><h2>{escape(meta.title)} ↗</h2><p>{escape(meta.desc)}</p><img src="assets/graphs/{cover}.svg" alt=""></a>')
assert cards
for old, current in {"Vidu-S3-Avatar-Pro": "Vidu-S3", "HunyuanImage-3.0-Instruct-Distil": "HunyuanImage-3.0"}.items():
    assert (site / "reports" / (current + ".html")).is_file()
    (site / "reports" / (old + ".html")).write_text(
        f'<!doctype html><meta charset="utf-8"><title>{current}</title>'
        f'<script>location.replace("{current}.html"+location.search+location.hash)</script>'
        f'<a href="{current}.html">{current}</a>', encoding="utf8")
(site / "index.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>InfraInsight · 模型结构分析</title>
<link rel="stylesheet" href="assets/site.css"><main>
<header><b>◈ InfraInsight</b><a href="https://github.com/jiangmengyu18/InfraInsight">GitHub ↗</a></header>
<section class="hero"><small>INFERENCE RESEARCH / {len(cards):02} 篇报告</small><h1>模型结构分析</h1>
<p>按模型系列对照变体，沿架构图核算张量形状、权重布局与缓存数据流。</p></section>
{''.join(cards)}<footer>InfraInsight · <a href="https://github.com/jiangmengyu18/InfraInsight/tree/main/.agents/skills">使用分析 Skills ↗</a></footer></main></html>""", encoding="utf8")
print("Built", len(cards), "reports")
