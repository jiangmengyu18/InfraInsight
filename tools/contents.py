"""Keep the report table of contents aligned with stable section and subsection IDs."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


SECTION = re.compile(r'<section id="([^"]+)"><h2>(\d+)\. (.*?)</h2>(.*?)</section>', re.S)
HEADING = re.compile(r'<h([34]) id="([^"]+)">(.*?)</h\1>', re.S)


def number_headings(html):
    def number_section(section):
        key, chapter, _, body = section.groups()
        subsection = detail = 0

        def number(match):
            nonlocal subsection, detail
            level, anchor, title = match.groups()
            if level == "3":
                subsection += 1
                detail = 0
            else:
                if not subsection:
                    raise ValueError(f"{key}: h4 before h3")
                detail += 1
            prefix = f"{chapter}.{subsection}" + (f".{detail}" if detail else "")
            title = re.sub(r"^(?:<span>)?\d+(?:\.\d+)+[ 　\t]+(?:</span>)?", "", title)
            return f'<h{level} id="{anchor}"><span>{prefix}　</span>{title}</h{level}>'

        return HEADING.sub(number, section.group())

    return SECTION.sub(number_section, html)


def contents(html):
    blocks = []
    assert number_headings(html) == html, "Run python tools/contents.py"
    assert len(HEADING.findall(html)) == len(re.findall(r"<h[34]\b", html)), "Missing heading ID"
    for key, number, title, body in SECTION.findall(html):
        links = [f'<a class="chapter" href="#{key}"><span>{int(number):02}</span>{title}</a>']
        for level, anchor, heading in HEADING.findall(body):
            style = "subsection" if level == "3" else "detail"
            links.append(f'<a class="{style}" href="#{anchor}">{heading}</a>')
        blocks.append('<div class="toc-group">' + ''.join(links) + '</div>')
    return '<nav aria-label="章节目录"><strong>目录</strong><div class="toc-list">' + ''.join(blocks) + '</div></nav>'


if __name__ == "__main__":
    for report in (ROOT / "reports").glob("*.html"):
        html = report.read_text(encoding="utf8")
        if "<section " in html:
            html = number_headings(html)
            updated = re.sub(r"<nav .*?</nav>", lambda _: contents(html), html, flags=re.S)
            report.write_bytes(updated.encode())
