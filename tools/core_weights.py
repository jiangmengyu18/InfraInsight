"""Resolve report operator names against the stored checkpoint tensor inventories."""
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def physical(row):
    _, dtype, shape, size, _ = row
    unit, divisor = ("MiB", 1048576) if size >= 1048576 else ("KiB", 1024) if size >= 1024 else ("B", 1)
    return f"[{','.join(map(str, shape))}] · {dtype} · {size / divisor:,.8g} {unit}"


def render(model, listing, seen):
    inventory = (ROOT / "assets/weights" / f"{model}.js").read_text(encoding="utf8")
    groups = json.loads(inventory.split("=", 1)[1].strip().rstrip(";"))
    pairs = {0: (0, 1)} if model == "hy" else {0: (1, 0), 3: (2, 3), 5: (4, 5)}
    compare = all(int(line.split()[2]) in pairs for line in listing.strip().splitlines())
    headers = ["图中算子", "检查点权重名", "逻辑 Shape"]
    headers += ["原始文件", "量化文件"] if compare else ["文件 Shape · 类型 · 大小"]
    headers.append("数量")
    lines = ['<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers)
             + "</tr></thead><tbody>"]
    for line in listing.strip().splitlines():
        graph, op, group, key, *logical = line.split()
        source = (ROOT / "assets/graphs" / f"{graph}.mmd").read_text(encoding="utf8")
        assert op in re.findall(r'\["([\w.]+)(?: ×\d+)?"\]', source), (graph, op)
        key, _, width = key.partition("@")
        group = int(group)
        records = []
        for index in pairs[group] if compare else [group]:
            rows = [r for r in groups[index]["rows"] if r[0] == key and (not width or str(r[2][-1]) == width)]
            if len(rows) > 1:
                rows = [r for r in rows if len(r[2]) > 1]
            record, = rows
            identity = (model, index, key, tuple(record[2]))
            assert identity not in seen, ("duplicate static weight", identity)
            seen.add(identity)
            records.append(record)
        count, = {r[4] for r in records}
        dims = logical[0] if logical else ",".join(map(str, records[0][2]))
        cells = [physical(r) for r in records]
        disk = "".join(f"<td>{cell}</td>" for cell in cells)
        if compare and cells[0] == cells[1]:
            disk = f'<td colspan="2">{cells[0]}</td>'
        label = groups[group]["name"].split(" · ")[0] + " · " if model == "vi" and compare else ""
        lines.append(f'<tr><td>{label}<a href="#{graph}">{op}</a></td><td><code>{escape(key)}</code></td>'
                     f'<td>[{dims}]</td>{disk}<td>{count}</td></tr>')
    return "\n".join(lines + ["</tbody></table></div>"])


def refresh(html):
    seen = set()

    def replace(match):
        model, listing = match.groups()
        return match[0].split("-->", 1)[0] + "-->\n" + render(model, listing, seen) + "\n<!-- /core -->"

    return re.sub(r"<!-- core (hy|vi)\n(.*?)-->.*?<!-- /core -->", replace, html, flags=re.S)


if __name__ == "__main__":
    for path in (ROOT / "reports").glob("*.html"):
        source = path.read_text(encoding="utf8")
        updated = refresh(source)
        if source != updated:
            path.write_bytes(updated.encode())
