"""Resolve report operator names against the stored checkpoint tensor inventories."""
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(model, listing):
    inventory = (ROOT / "assets/weights" / f"{model}.js").read_text(encoding="utf8")
    groups = json.loads(inventory.split("=", 1)[1].strip().rstrip(";"))
    lines = ['<div class="scroll"><table><thead><tr><th>图中算子</th><th>检查点权重名</th>'
             '<th>逻辑 Shape</th><th>文件 Shape · 类型</th><th>单张量</th><th>数量</th></tr></thead><tbody>']
    for line in listing.strip().splitlines():
        graph, op, group, key, *logical = line.split()
        source = (ROOT / "assets/graphs" / f"{graph}.mmd").read_text(encoding="utf8")
        assert op in re.findall(r'\["([\w.]+)(?: ×\d+)?"\]', source), (graph, op)
        key, _, width = key.partition("@")
        record, = [row for row in groups[int(group)]["rows"] if row[0] == key and len(row[2]) > 1 and (not width or str(row[2][-1]) == width)]
        _, dtype, shape, size, count = record
        disk = ",".join(map(str, shape))
        dims = logical[0] if logical else disk
        amount = f"{size / 1048576:,.5f}".rstrip("0").rstrip(".") + " MiB" if size >= 1048576 else f"{size / 1024:g} KiB"
        lines.append(f'<tr><td><a href="#{graph}">{op}</a></td><td><code>{escape(key)}</code></td>'
                     f'<td>[{dims}]</td><td>[{disk}] · {dtype}</td><td>{amount}</td><td>{count}</td></tr>')
    return "\n".join(lines + ["</tbody></table></div>"])


def refresh(html):
    def replace(match):
        model, listing = match.groups()
        return match[0].split("-->", 1)[0] + "-->\n" + render(model, listing) + "\n<!-- /core -->"

    return re.sub(r"<!-- core (hy|vi)\n(.*?)-->.*?<!-- /core -->", replace, html, flags=re.S)


if __name__ == "__main__":
    for path in (ROOT / "reports").glob("*.html"):
        source = path.read_text(encoding="utf8")
        updated = refresh(source)
        if source != updated:
            path.write_bytes(updated.encode())
