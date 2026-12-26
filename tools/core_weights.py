"""Resolve report operator names against the stored checkpoint tensor inventories."""
import json
import re
from html import escape
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def physical(row):
    _, dtype, shape, size, _ = row
    unit, divisor = ("MiB", 1048576) if size >= 1048576 else ("KiB", 1024) if size >= 1024 else ("B", 1)
    return f"[{','.join(map(str, shape))}] · {dtype} · {size / divisor:,.8g} {unit}"


def summary(model, groups):
    fields = "精度 / 分片数 / 张量数 / 权重大小"
    lines = ['<div class="scroll"><table>', '<tr><th>模型 / 模块</th><th>参数量</th>'
             f'<th>原始文件（{fields}）</th><th>量化文件（{fields}）</th></tr>']

    def disk(index, precision):
        if index is None:
            return "—"
        group = groups[index]
        return f"{precision} / {group['files']} / {group['tensors']} / {group['size'] / 2**30:.2f} GiB"

    def add(label, raw, dtype, quant=None, mode=None):
        source = groups[raw if raw is not None else quant]
        # Refiner INT8 matrices are unpacked. Exclude their separate scales.
        total = sum(prod(shape) * count for key, _, shape, _, count in source["rows"]
                    if not key.endswith(".weight_scale"))
        lines.append(f"<tr><td>{label}</td><td>{total / 1e9:.2f}B</td>"
                     f"<td>{disk(raw, dtype)}</td><td>{disk(quant, mode)}</td></tr>")

    if model in ("mg", "lb"):
        for i, group in enumerate(groups):
            formats = sorted({r[1] for r in group["rows"]})
            add(escape(group["name"]), i, " + ".join(formats))
    elif model == "vi":
        add("T5Gemma", 11, "BF16")
        add("LightVAE", 10, "FP32")
        add("Avatar Pro", 1, "BF16", 0, "W4A8")
        add("Avatar Mini", 2, "BF16", 3, "INT8")
        add("Avatar Refiner", None, None, 8, "INT8")
        add("Avatar · Wav2Vec2", 12, "FP32")
        add("Avatar · DAC", 13, "FP32")
        add("Editing Pro", 4, "BF16", 5, "W4A8")
        add("Editing Mini", 6, "BF16", 7, "INT8")
        add("Editing Refiner", None, None, 9, "INT8")
    else:
        add("Base", 2, "BF16 + FP32")
        # Instruct has a published file index only, no local tensor inventory.
        lines.append("<tr><td>Instruct</td><td>约 83.01B（配置推算）</td>"
                     "<td>未核验 / 32 / 5161 / 156.97 GiB</td><td>—</td></tr>")
        add("Instruct-Distil", 0, "BF16 + FP32", 1, "MXFP8")
    return "\n".join(lines + ["</table></div>"])


def inventory_for(model):
    inventory = (ROOT / "assets/weights" / f"{model}.js").read_text(encoding="utf8")
    return json.loads(inventory.split("=", 1)[1].strip().rstrip(";"))


def render(model, listing, seen):
    groups = inventory_for(model)
    pairs = {0: (0, 1)} if model == "hy" else {0: (1, 0), 3: (2, 3), 5: (4, 5)}
    compare = model in ("vi", "hy") and all(int(line.split()[2]) in pairs for line in listing.strip().splitlines())
    headers = ["图中算子", "检查点权重名", "逻辑 Shape"]
    headers += ["原始文件", "量化文件"] if compare else ["文件 Shape · 类型 · 大小"]
    headers.append("数量")
    lines = ['<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers)
             + "</tr></thead><tbody>"]
    for line in listing.strip().splitlines():
        graph, op, group, key, *logical = line.split()
        # Validate the operator against the graph even when a task has its own section.
        graph, _, section = graph.partition("#")
        source = (ROOT / "assets/graphs" / f"{graph}.mmd").read_text(encoding="utf8")
        assert op in re.findall(r'\["([\w.]+)(?: ×\d+)?"\]', source), (graph, op)
        key, _, width = key.partition("@")
        group = int(group)
        records = []
        for index in pairs[group] if compare else [group]:
            rows = [r for r in groups[index]["rows"] if r[0] == key]
            if width:
                dims = list(map(int, width.split(",")))
                rows = [r for r in rows if (r[2] if len(dims) > 1 else r[2][-1:]) == dims]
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
        label = ""
        if model == "vi":
            # Identical layouts can share a row, even for independent checkpoints.
            peer = {0: (4, 5), 3: (6, 7), 8: (9,)}.get(group)
            if peer and all(r in groups[j]["rows"] for r, j in zip(records, peer)):
                label = {0: "Pro", 3: "Mini", 8: "Refiner"}[group] + " · "
            else:
                label = groups[group]["name"].split(" · ")[0] + " · "
        lines.append(f'<tr><td>{label}<a href="#{section or graph}">{op}</a></td><td><code>{escape(key)}</code></td>'
                     f'<td>[{dims}]</td>{disk}<td>{count}</td></tr>')
    return "\n".join(lines + ["</tbody></table></div>"])


def refresh(html):
    # Source-only reports have symbolic matrices, never a checkpoint inventory.
    if '<meta name="weight-evidence" content="source-only">' in html:
        assert '<!-- core ' not in html and 'assets/weights/' not in html
        assert 'id="parameters"' in html and '逻辑权重 Shape' in html and '待核验' in html
        return html
    seen = set()
    model = re.search(r"<!-- core (hy|vi|mg|lb)\n", html)[1]
    html = re.sub(r'(<h4 id="weight-summary">.*?</h4>\s*)<div class="scroll"><table>.*?</table></div>',
                  lambda m: m[1] + summary(model, inventory_for(model)), html, count=1, flags=re.S)

    def replace(match):
        model, listing = match.groups()
        return match[0].split("-->", 1)[0] + "-->\n" + render(model, listing, seen) + "\n<!-- /core -->"

    return re.sub(r"<!-- core (hy|vi|mg|lb)\n(.*?)-->.*?<!-- /core -->", replace, html, flags=re.S)


if __name__ == "__main__":
    for path in (ROOT / "reports").glob("*.html"):
        source = path.read_text(encoding="utf8")
        updated = refresh(source)
        if source != updated:
            path.write_bytes(updated.encode())
