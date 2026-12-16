"""Generate GitHub-readable reports from the repository HTML format."""
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
reader = root / "read"
reader.mkdir(exist_ok=True)
index = ["# InfraInsight · 模型架构与推理", "选择模型进入报告。点击结构图可查看原图，图下附有 Mermaid 源码。"]


def graph(match):
    key, caption, legend = match.groups()
    base = f"../assets/graphs/{key}"
    return (f"\n\n**{caption}**\n\n[![{caption}]({base}.svg)]({base}.svg)"
            f"\n\n{legend}\n\n[Mermaid 源码]({base}.mmd)\n\n")


for report in sorted((root / "reports").glob("*.html")):
    html = report.read_text(encoding="utf8")
    title = re.search(r"<title>(.*?)</title>", html)[1]
    desc = re.search(r'<meta name="description" content="([^"]+)"', html)[1]
    desc = desc.replace('可切换窗口查看每次前向的输入。', '对照首窗、后续窗口与历史上限。')
    index.extend([f"## [{title} →]({report.stem}.md)", desc])
    sections = re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>(.*?)</section>', html, re.S)
    toc = "\n".join(f"- [{heading}](#{key})" for key, heading, _ in sections)
    out = [f"[← 全部报告](README.md)\n\n# {title}", desc, "## 目录", toc]
    for key, heading, body in sections:
        body = re.sub(r'<figure data-graph="([^"]+)">\s*<figcaption><b>(.*?)</b>.*?<p class="legend">(.*?)</p>\s*</figure>',
                      graph, body, flags=re.S)
        body = re.sub(r'<div class="panel"><div class="steps">.*?</p></div>',
                      '<p>第 1 至 8 步依次执行 32、32、32、32、1、32、1、32 层。第 5 步读第 4 步残差，第 7 步读第 6 步残差。</p>',
                      body, flags=re.S)
        body = re.sub(r'<div class="panel"><div class="line">.*?</p></div>',
                      '<p>第 1、2、8 窗的视频 K/V 长度分别为 2337 + T、4090 + T、12855 + T。'
                      '第 8 窗是推演。首窗另有预填充和干净写回。</p>', body, flags=re.S)
        if 'class="mask"' in body:
            matrix = "\n".join(" ".join("🟩" if i >= 3 and j >= 3 else "🟦" if j <= i else "⬜"
                                         for j in range(6)) for i in range(6))
            body = re.sub(r'<div class="mask">.*?</div>', '\n\n<pre>'+matrix+'</pre>\n\n', body, flags=re.S)
        body = re.sub(r' (class|style|id)="[^"]*"', '', body)
        body = re.sub(r'</(p|h3|details)>', r'</\1>\n\n', body)
        assert '<button' not in body and '<figure' not in body and '<script' not in body
        out.append(f'<a name="{key}"></a>\n\n## {heading}\n\n{body.strip()}')
    (reader / (report.stem + ".md")).write_text("\n\n".join(out)+"\n", encoding="utf8")
(reader / "README.md").write_text("\n\n".join(index)+"\n", encoding="utf8")
