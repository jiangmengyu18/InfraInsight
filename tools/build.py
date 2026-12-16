"""Build a local index and offline copies of the HTML reports."""
import shutil
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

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
site = root / "_site"
if site.exists():
    shutil.rmtree(site)
(site / "reports").mkdir(parents=True)
shutil.copytree(root / "assets", site / "assets")
cards = []
for p in sorted((root / "reports").glob("*.html")):
    meta = Meta()
    meta.feed(p.read_text(encoding="utf8"))
    assert meta.title and meta.desc and not meta.links - meta.ids, (p, meta.links - meta.ids)
    shutil.copy(p, site / "reports")
    cards.append(f'<a class="card" href="reports/{quote(p.name)}"><small>REPORT / {len(cards)+1:02}</small><h2>{escape(meta.title)} ↗</h2><p>{escape(meta.desc)}</p></a>')
assert cards
(site / "index.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>InfraInsight · 模型架构与推理</title>
<link rel="stylesheet" href="assets/site.css"><main>
<header><b>◈ InfraInsight</b><a href="https://github.com/jiangmengyu18/InfraInsight">GitHub ↗</a></header>
<section class="hero"><small>INFERENCE RESEARCH / {len(cards):02} 篇报告</small><h1>模型架构与推理</h1>
<p>沿着一次真实请求，查看张量形状、并行通信和推理结果。</p></section>
{''.join(cards)}<footer>InfraInsight · <a href="https://github.com/jiangmengyu18/InfraInsight/tree/main/.agents/skills">使用分析 Skills ↗</a></footer></main></html>""", encoding="utf8")
print("Built", len(cards), "reports")
