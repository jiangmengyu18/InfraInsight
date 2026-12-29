"""Generate GitHub-readable reports from the repository HTML format."""
import re
import json
from homepage import project
from pathlib import Path
from diagrams import MAP, detail_links
from contents import HEADING, number_headings

root = Path(__file__).resolve().parents[1]
reader = root / "read"
reader.mkdir(exist_ok=True)
brand = project(json.loads((root / "infra.json").read_text("utf8")))
index = [f"# {brand['name']} · 模型结构分析", "选择模型进入报告。点击结构图可查看原图，图下附有 Mermaid 源码。"]


def site(link):
    return " / ".join(filter(None, (link.get("scope"), link["op"])))


def graph(match):
    key, caption, legend = match.groups()
    base = f"../assets/graphs/{key}"
    info = MAP[key]
    sources = [f"[{parent['title']} / {site(link)}](#{source})"
               for source, parent in MAP.items() for link in parent["links"] if link["to"] == key]
    targets = [f"[{site(link)} · {link['kind']} → {MAP[link['to']]['title']}](#{link['to']})"
               for link in info["links"]]
    details = [f"[{site(link)} → {headings[link['to']]}](#{link['to']})" for link in detail_links(key)]
    context = info["note"]
    for label, links in (("上层", sources), ("下层与关联图", targets), ("正文与表格", details)):
        if links:
            context += f"\n\n{label}　" + " · ".join(dict.fromkeys(links))
    return (f'\n\n<a name="{key}"></a>\n\n**{caption}**\n\n{context}\n\n[![{caption}]({base}.svg)]({base}.svg)'
            f"\n\n{legend}\n\n[Mermaid 源码]({base}.mmd)\n\n")


def mask_reader(match):
    # GitHub sanitizes scripts. Keep each stage as a native disclosure.
    block = match.group()
    back = re.search(r'<a class="fa-return".*?</a>', block)[0]
    entries = re.findall(r'<details data-stage="[^>]*>(.*?)</details>', block, re.S)
    panels = ["<details>" + entry + "</details>" for entry in entries]
    assert len(panels) == block.count("<details")
    return "\n\n" + back + "\n\n" + "\n\n".join(panels) + "\n\n"


for report in sorted((root / "reports").glob("*.html")):
    html = report.read_text(encoding="utf8")
    title = re.search(r"<title>(.*?)</title>", html)[1]
    desc = re.search(r'<meta name="description" content="([^"]+)"', html)[1]
    index.extend([f"## [{title} →]({report.stem}.md)", desc])
    assert number_headings(html) == html, "Run python tools/contents.py"
    html = re.sub(r'<!-- core (?:hy|vi|mg|lb).*?-->|<!-- /core -->', '', html, flags=re.S)
    html = HEADING.sub(lambda m: m.group().replace("<span>", "").replace("</span>", ""), html)
    sections = re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>(.*?)</section>', html, re.S)
    headings = {key: label for _, key, label in HEADING.findall(html)}
    captions = dict(re.findall(r'<figure data-graph="([^"]+)".*?<figcaption><b>(图 [0-9]+)', html, re.S))
    backlinks = {}
    for source in re.findall(r'<figure data-graph="([^"]+)"', html):
        for link in detail_links(source):
            backlinks.setdefault(link["to"], {}).setdefault(source, []).append(site(link))

    def render_heading(match):
        level, anchor, title = match.groups()
        sources = [f"[{captions[key]} {' / '.join(ops)}](#{key})"
                   for key, ops in backlinks.get(anchor, {}).items()]
        back = "\n\n返回关联图　" + " · ".join(sources) if sources else ""
        if anchor == "weights":
            back += f"\n\n[在线查询完整权重]({brand['pages']}/reports/{report.name}#weights)"
        return f'\n\n<a name="{anchor}"></a>\n\n<h{level}>{title}</h{level}>{back}\n\n'

    entries = []
    for key, heading, body in sections:
        entries.append(f"- [{heading}](#{key})")
        for level, anchor, label in HEADING.findall(body):
            indent = "  " * (int(level) - 2)
            entries.append(f"{indent}- [{label}](#{anchor})")
    toc = "\n".join(entries)
    facts = re.findall(r'<a href="#([^"]+)"><span>([^<]+)</span><b>([^<]+)</b><span>([^<]+)</span></a>', html.split("</section>", 1)[0])
    overview = ["| 核心规格 | 配置 | 说明 |", "| --- | --- | --- |"]
    for target, name, value, note in facts:
        assert target in headings
        overview.append(f"| [{name}](#{target}) | **{value}** | {note} |")
    out = [f"[← 全部报告](README.md)\n\n# {title}", desc]
    if facts:
        out.append("\n".join(overview))
    out.extend(["## 目录", toc])
    for key, heading, body in sections:
        body = re.sub(r'<figure data-graph="([^"]+)" id="\1">\s*<figcaption><b>(.*?)</b>.*?<p class="legend">(.*?)</p>\s*</figure>',
                      graph, body, flags=re.S)
        body = re.sub(r'<div class="panel"><div class="steps">.*?</p></div>',
                      '<p>第 1 至 8 步依次执行 32、32、32、32、1、32、1、32 层。第 5 步读第 4 步残差，第 7 步读第 6 步残差。</p>',
                      body, flags=re.S)
        body = re.sub(r'<div class="panel"><div class="line">.*?</p></div>',
                      '<p>First Chunk 的视频 K/V 长度为 2337 + T。Subsequent Chunk 从 4090 + T 增至 12855 + T。'
                      'First Chunk 额外执行 PortraitPrefill 和 CleanForward。</p>', body, flags=re.S)
        body = re.sub(r'<!-- fa [^>]+-->.*?<!-- /fa -->', mask_reader, body, flags=re.S)
        body = HEADING.sub(render_heading, body)
        body = re.sub(r' (class|style|id|data-tensor)="[^"]*"', '', body)
        body = re.sub(r'</(p|h[34]|details)>', r'</\1>\n\n', body)
        assert '<button' not in body and '<figure' not in body and '<script' not in body
        out.append(f'<a name="{key}"></a>\n\n## {heading}\n\n{body.strip()}')
    (reader / (report.stem + ".md")).write_text("\n\n".join(out)+"\n", encoding="utf8", newline="\n")
(reader / "README.md").write_text("\n\n".join(index)+"\n", encoding="utf8", newline="\n")
