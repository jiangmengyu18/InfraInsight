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
    assert visited == set(keys), ("unreachable diagrams", set(keys) - visited)


def generate():
    for key, info in MAP.items():
        tree = ElementTree.parse(ROOT / "assets/graphs" / (key + ".svg")).getroot()
        parents = {child: parent for parent in tree.iter() for child in parent}
        nodes = {n.get("id").rsplit("-", 1)[0]: n for n in tree.iter()
                 if "node" in n.get("class", "").split()}
        for link in info["links"]:
            node = nodes["flowchart-" + link["id"]]
            name = "".join(node.itertext()).split("×")[0].strip()
            assert name == link["op"], (key, link["id"], name, link["op"])
            link["box"] = bounds(tree, node, parents)
    return "const diagramIndex = " + json.dumps(MAP, ensure_ascii=False, indent=2) + ";\n"


if __name__ == "__main__":
    (ROOT / "assets/diagram-index.js").write_bytes(generate().encode())
