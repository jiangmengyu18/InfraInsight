"""Bind report call sites to the corresponding rendered Mermaid nodes."""
import json
import re
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
MAP = json.loads((ROOT / "tools/diagram-links.json").read_text(encoding="utf8"))


def bounds(tree, node, parents):
    """Map local rectangles and nested group translations into viewBox percentages."""
    left, top, width, height = map(float, tree.get("viewBox").split())
    rect = node.find("{*}rect")
    x, y, w, h = (float(rect.get(k)) for k in ("x", "y", "width", "height"))
    while node is not None:
        transform = node.get("transform")
        if transform:
            assert transform.startswith("translate(") and transform.count("(") == 1, transform
            dx, dy = map(float, transform[10:-1].replace(",", " ").split())
            x, y = x + dx, y + dy
        node = parents.get(node)
    assert left <= x < x+w <= left+width+0.1 and top <= y < y+h <= top+height+0.1
    return [round(v * 100, 5) for v in ((x-left)/width, (y-top)/height, w/width, h/height)]


def edges(source):
    row = r'^\s*(\w+)(?:\["[^"]+"\])?\s+(?:-->|-\.->)\|"(\w+): \[([^]]+)\][^"]*"\|\s*(\w+)'
    return re.findall(row, source, re.M)


def validate_interfaces(keys):
    """Compare every parent port to a child boundary, allowing declared specializations."""
    graphs = {}
    boundaries = {}
    for key in keys:
        source = (ROOT / "assets/graphs" / (key + ".mmd")).read_text(encoding="utf8")
        rows = edges(source)
        assert rows and len(rows) == source.count('->|"'), (key, "unparsed edge")
        graphs[key] = rows
        names = dict(re.findall(r'(\w+)\["([^"]+)"\]', source))
        starts = {a for a, _, _, _ in rows}
        ends = {b for _, _, _, b in rows}
        inputs, outputs = set(), set()
        for a, name, shape, b in rows:
            if a not in ends:
                assert names[a] == name, (key, "input", names[a], name)
                inputs.add((name, shape))
            if b not in starts:
                assert names[b] == name, (key, "output", names[b], name)
                outputs.add((name, shape))
        boundaries[key] = inputs, outputs
        info = MAP[key]
        labels = {op.split(' ×')[0] for op in names.values()}
        for op in info.get("requires", []):
            assert op in labels, (key, "missing operation", op)
        for op in info.get("excludes", []):
            assert op not in labels, (key, "operation belongs in another diagram", op)

    for key, rows in graphs.items():
        for link in MAP[key]["links"]:
            target, node = link["to"], link["id"]
            child = MAP[target]
            assert any(node in (a, b) for a, _, _, b in rows), (key, node)
            assert link["op"] == child["caller"], (key, node, "wrong module", target)
            if link["kind"] in ("并行布局", "跨步复用"):
                assert child["relation"] == link["kind"], (key, node, target)
            else:
                assert "relation" not in child, (key, node, target)
            for a, name, shape, b in rows:
                if node not in (a, b):
                    continue
                direction = 0 if b == node else 1
                if "ports" in link:
                    assert name == link["ports"][direction], (key, node, "wrong branch", name)
                expected = child.get("shapes", {}).get(shape, shape)
                choices = boundaries[target][direction]
                assert (name, expected) in choices, (
                    key, node, target, "input" if b == node else "output", name, expected, choices)


def validate(keys):
    start, = [k for k in keys if k.endswith("-series")]
    visited = set()

    def visit(key, trail):
        assert key in keys and key in MAP, (key, "unknown figure")
        assert key not in trail, (key, "circular drill-down")
        if key in visited:
            return
        visited.add(key)
        for link in MAP[key]["links"]:
            visit(link["to"], trail + [key])
    visit(start, [])
    for key in keys:
        for ancestor in MAP[key].get("context", {}):
            assert ancestor in keys, (key, "unknown task", ancestor)
            pending = [ancestor]
            seen = set()
            while pending:
                parent = pending.pop()
                if parent not in seen:
                    seen.add(parent)
                    pending.extend(link["to"] for link in MAP[parent]["links"])
            assert key in seen, (key, "unreachable from task", ancestor)
    validate_interfaces(keys)
    assert visited == set(keys), ("unreachable diagrams", set(keys) - visited)


def detail_links(key):
    for node, (op, target, *scope) in MAP[key].get("details", {}).items():
        yield {"id": node, "op": op, "to": target, "kind": "说明",
               **({"scope": scope[0]} if scope else {})}


def generate():
    public = {}
    for key, info in MAP.items():
        tree = ElementTree.parse(ROOT / "assets/graphs" / (key + ".svg")).getroot()
        parents = {child: parent for parent in tree.iter() for child in parent}
        nodes = {n.get("id").rsplit("-", 1)[0]: n for n in tree.iter()
                 if "node" in n.get("class", "").split()}
        links = info["links"] + list(detail_links(key))
        public[key] = {field: info[field] for field in ("title", "note", "context") if field in info}
        public[key]["links"] = links
        for link in links:
            node = nodes["flowchart-" + link["id"]]
            name = "".join(node.itertext()).split("×")[0].strip()
            assert name == link["op"], (key, link["id"], name, link["op"])
            link["box"] = bounds(tree, node, parents)
    return "const diagramIndex = " + json.dumps(public, ensure_ascii=False, indent=2) + ";\n"


if __name__ == "__main__":
    (ROOT / "assets/diagram-index.js").write_bytes(generate().encode())
