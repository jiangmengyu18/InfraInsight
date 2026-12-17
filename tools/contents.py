"""Keep the report table of contents aligned with stable section and subsection IDs."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def contents(html):
    blocks = []
    for key, number, title, body in re.findall(
        r'<section id="([^"]+)"><h2>(\d+)\. (.*?)</h2>(.*?)</section>', html, re.S
    ):
        links = [f'<a class="chapter" href="#{key}"><span>{int(number):02}</span>{title}</a>']
        children = re.findall(r'<h3 id="([^"]+)">(.*?)</h3>', body)
        assert len(children) == body.count("<h3"), (key, "each h3 needs an id")
        for anchor, heading in children:
            links.append(f'<a class="subsection" href="#{anchor}">{heading}</a>')
        blocks.append('<div class="toc-group">' + ''.join(links) + '</div>')
    return '<nav aria-label="章节目录"><strong>目录</strong><div class="toc-list">' + ''.join(blocks) + '</div></nav>'


if __name__ == "__main__":
    for report in (ROOT / "reports").glob("*.html"):
        html = report.read_text(encoding="utf8")
        if "<section " in html:
            updated = re.sub(r"<nav .*?</nav>", lambda _: contents(html), html, flags=re.S)
            report.write_bytes(updated.encode())
