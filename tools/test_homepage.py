"""Offline tests for the generated landing page. No network or installed plugins."""
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import homepage


def reject(action, needle):
    try:
        action()
    except ValueError as exc:
        assert needle in str(exc), exc
    else:
        raise AssertionError(f"Unexpected success: {needle}")


HEADER = "## 重要更新\n\n| 日期 | 功能 | 更新内容 |\n|:---|:---|:---|\n"


def test_updates():
    def render(rows, today=date(2024, 8, 31)):
        return homepage.recent(homepage.highlights(HEADER + rows), today)

    initial = "| 2024-02-29 | A | 闰日边界 |\n"
    rows = initial + "| 2024-02-28 | A | 过期 |\n| 2024-09-01 | B | 预告 |\n"
    text = render(rows + "## 维护记录\n| 2024-07-01 | C | 例行升级 |")
    assert "闰日边界" in text and all(s not in text for s in ("过期", "预告", "例行升级"))
    assert "暂无" in render(initial, date(2024, 9, 1))
    assert "跨年" in render("| 2023-09-30 | A | 跨年 |", date(2024, 3, 31))
    rows = "".join(f"| 2024-03-{i:02d} | A | 第{i}项 |\n" for i in range(1, 10))
    text = render(rows + "| 2024-03-09 | B | 同日第二项 |\n")
    assert text.count("| 2024-") == 8 and "第2项" not in text
    assert text.index("第9项") < text.index("同日第二项") < text.index("第8项")
    reject(lambda: render(initial * 2), "combine entries")
    reject(lambda: render("| 2024-02-01 | A |"), "Invalid CHANGELOG")
    reject(lambda: render("| 2024-02-31 | A | bad |"), "Invalid CHANGELOG.md date")

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        history = root / "CHANGELOG.md"
        home = root / "README.md"
        history.write_text(HEADER + initial, "utf8")
        saved = "<!-- updates: 2024-08-31 -->\n\n" + render(initial)
        home.write_text(saved, "utf8")
        assert homepage.update_table(root, False, date(2025, 1, 1)) == saved
        (root / ".git").mkdir()
        assert "暂无" in homepage.update_table(root, False, date(2024, 9, 1))
        assert history.read_text("utf8") == HEADER + initial
        assert home.read_text("utf8") == saved


def test():
    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        root = Path(tmp)
        for folder in ("tools", "reports", "assets", ".agents/skills", "docs"):
            (root / folder).mkdir(parents=True)
        data = dict(project=dict(owner="org", name="example", branch="main"),
                    skills={}, upstreams={}, usage={}, schedules={})
        home = root / "README.md"
        cover = root / "assets/cover.svg"
        template = root / "tools/README.template.md"
        guide = root / "docs/operations.md"
        guide.write_text("intro\n<!-- install:start -->\n<!-- install:end -->\n"
                         "<!-- dependencies:start -->\n<!-- dependencies:end -->\nnotes", "utf8")
        (root / ".git").mkdir()
        history = root / "CHANGELOG.md"
        history.write_text(HEADER, "utf8")
        template.write_text("$repo\n$skills\n$tasks\n$reports\n$updates\n", "utf8")
        (root / "tools/cover.template.svg").write_text("<svg>$name</svg>", "utf8")

        def check():
            homepage.sync(root, data, "")

        def generate():
            homepage.sync(root, data, "", True)
            check()
            return home.read_text("utf8")

        generate()
        stamp = homepage.beijing_today()
        history.write_text(HEADER + f"| {stamp} | 新功能 | 支持选择安装 |\n", "utf8")
        reject(check, "Stale README")
        assert "支持选择安装" in generate()
        skill = root / ".agents/skills/sample/SKILL.md"
        skill.parent.mkdir()
        skill.write_text("---\nname: sample\n---\n", "utf8")
        reject(check, "sample")
        data["skills"]["sample"] = dict(title="示例", example="A | B", output="结果")
        reject(check, "Stale README")
        text = generate()
        assert r"A \| B" in text and "[示例](.agents/skills/sample/SKILL.md)" in text
        data["skills"]["sample"]["example"] = "修改后的问法"
        reject(check, "Stale README")
        assert "修改后的问法" in generate()
        data["schedules"]["sample"] = dict(times=["10:00"], summary="每日查询")
        data["upstreams"]["test"] = "https://example.org/tool"
        reject(check, "upstream")
        data["usage"]["test"] = "查看数据"
        assert "10:00" in generate() and "查看数据" in guide.read_text("utf8")
        assert "查看数据" not in home.read_text("utf8")
        original = guide.read_text("utf8")
        guide.write_text(original.replace("查看数据", "outdated"), "utf8")
        reject(check, "Stale operations.md")
        generate()
        assert original == guide.read_text("utf8")
        data["schedules"]["sample"]["times"] = ["12:30"]
        reject(check, "Stale README")
        assert "12:30" in generate()
        report = root / "reports/demo.html"
        html = '<title>Demo</title><meta name="description" content="First。More">'
        report.write_text(html, "utf8")
        reject(check, "Stale README")
        assert "reports/demo.html) | First |" in generate()
        html += '<meta name="reading-anchor" content="missing">'
        report.write_text(html, "utf8")
        reject(check, "missing #missing")
        report.write_text(html + '<h2 id="missing">Heading</h2>', "utf8")
        assert "demo.html#missing" in generate()
        report.unlink()
        skill.unlink()
        reject(check, "sample")
        data["skills"].clear()
        data["schedules"].clear()
        text = generate()
        assert "demo.html" not in text and "示例" not in text
        data["project"]["name"] = "moved"
        reject(check, "Stale cover")
        assert "org/moved" in generate() and "moved" in cover.read_text("utf8")
        assert "org/moved.git" in guide.read_text("utf8") and "org/example.git" not in guide.read_text("utf8")
        assert guide.read_text("utf8").startswith("intro") and guide.read_text("utf8").endswith("notes")
        before = home.stat().st_mtime_ns
        assert generate() == home.read_text("utf8") and before == home.stat().st_mtime_ns
        template.write_text("![mask](assets/masks/example.svg)", "utf8")
        reject(check, "Keep mask previews")
        template.write_text("[bad link](missing.md)", "utf8")
        reject(check, "Missing README link")
        assert home.stat().st_mtime_ns == before


if __name__ == "__main__":
    test_updates()
    test()
    print("PASS recent updates, catalog, reports, schedules, links, rename and idempotence")
