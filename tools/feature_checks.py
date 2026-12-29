"""Offline checks for each registered capability, including new features in an existing skill."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".agents/skills"
ADMIN = BASE / "codex-plugin-maintenance/scripts"
HEADER = "| 功能标识 | 反馈来源 | 观测指标 | 复核时机 | 改进条件 | 回退条件 |"


def validate(base, skills):
    """Check the catalog and test names without executing a plugin or a command from the manifest."""
    registered = {}
    for skill, item in skills.items():
        if not re.fullmatch(r"[a-z0-9-]+", skill):
            raise ValueError(f"Invalid skill name: {skill}")
        names = item.get("features")
        if not isinstance(names, list) or not names or not all(
                isinstance(n, str) and re.fullmatch(r"[a-z][a-z0-9_]*", n) for n in names):
            raise ValueError(f"{skill}: register features in infra.json")
        text = (base / skill / "SKILL.md").read_text("utf8")
        headings = re.split(r"^## 自主优化[ \t]*$", text, flags=re.M)
        if len(headings) != 2 or text.count(HEADER) != 1 or HEADER not in headings[-1].split("\n## ", 1)[0]:
            raise ValueError(f"{skill}: missing or duplicate 自主优化 table")
        section = text.split(HEADER, 1)[1].strip().split("\n\n")[0].splitlines()
        if not section or not re.fullmatch(r"\|(?: *:?-{3,}:? *\|){6}", section[0]):
            raise ValueError(f"{skill}: invalid 自主优化 header")
        seen = set()
        for line in section[1:]:
            parts = [v.strip() for v in line.split("|")]
            if len(parts) != 8 or parts[0] or parts[-1]:
                raise ValueError(f"{skill}: invalid 自主优化 row")
            feature = parts[1]
            for tag, value in zip(HEADER.strip("|").split("|")[1:], parts[2:-1]):
                if len(value) < 3 or re.fullmatch(r"[-—. …]+|待补.*|待定.*|待完善.*|暂无.*|todo.*|tbd.*|n/a", value, re.I):
                    raise ValueError(f"{skill}/{feature}: missing {tag.strip()}")
            if feature in seen or feature in registered:
                raise ValueError(f"{skill}: duplicate feature {feature}")
            seen.add(feature)
        if set(names) != seen or len(names) != len(seen):
            raise ValueError(f"{skill}: align infra.json features and 自主优化 rows: {sorted(set(names)^seen)}")
        for feature in names:
            registered[feature] = skill
            for outcome in ("success", "failure"):
                method = f"test_{feature}_{outcome}"
                if not callable(getattr(Cases, method, None)):
                    raise ValueError(f"{skill}: missing offline test Cases.{method}")
    return registered


def load(path):
    spec = importlib.util.spec_from_file_location("check_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Cases(unittest.TestCase):
    def weights(self, offset):
        module = load(BASE / "model-architecture/scripts/weights.py")
        header = json.dumps({"x": {"data_offsets": [offset, 8], "dtype": "F32", "shape": [2]}}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "test.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))
            return module.inventory(tmp)

    def test_architecture_success(self):
        self.assertEqual(self.weights(0)["elements"], 2)

    def test_architecture_failure(self):
        with self.assertRaises(ValueError):
            self.weights(1)

    def test_modeling_success(self):
        check = load(BASE / "inference-modeling/scripts/check.py")
        self.assertEqual(check.positive("0.75"), 0.75)

    def test_modeling_failure(self):
        check = load(BASE / "inference-modeling/scripts/check.py")
        for value in ("nan", "-1", "0", "inf"):
            with self.assertRaises(argparse.ArgumentTypeError):
                check.positive(value)

    def test_servers_success(self):
        daily = load(BASE / "server-management/daily.py")
        sample = dict(can_control=True, keepalive={"enabled": True}, monitor_count=0, worker_count=0,
                      service="ActiveState=inactive\nUnitFileState=enabled", paused=True,
                      pause_due=True, pause_revision="current")
        self.assertEqual(daily.next_action(sample), "reset-daily-pause")

    def test_servers_failure(self):
        daily = load(BASE / "server-management/daily.py")
        self.assertEqual(daily.decision({}, {"machine_sha256": "fixture"}, {}), "query-only")
        self.assertEqual(daily.next_action({"can_control": False}), "query-only")

    def test_frontier_success(self):
        tracker = load(BASE / "ai-frontier/scripts/track.py")
        result = tracker.usage([(300, 15, 200)], {"300": {"remaining_pct": 0}}, 100)
        self.assertTrue(result["300"]["available_again"])

    def test_frontier_failure(self):
        tracker = load(BASE / "ai-frontier/scripts/track.py")
        self.assertEqual(tracker.usage([], {}, 100), {})
        with self.assertRaises(ValueError):
            tracker.usage([(300, 101, 200)], {}, 100)

    def test_plugins_success(self):
        rules = load(ADMIN / "rules.py")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self.assertEqual(rules.sync(home, home / "local", True), "updated")
            self.assertEqual(rules.sync(home, home / "local"), "unchanged")

    def test_plugins_failure(self):
        rules = load(ADMIN / "rules.py")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / "AGENTS.md"
            body = b"<!-- codex-plugin-maintenance:start -->"
            path.write_bytes(body)
            with self.assertRaises(ValueError):
                rules.sync(home, home / "local", True)
            self.assertEqual(path.read_bytes(), body)

    def test_improvement_success(self):
        review = load(ADMIN / "improvement.py")
        with tempfile.TemporaryDirectory() as tmp:
            row = {"started": 1, "events": {}, "metrics": {}}
            queue = review.discover(row, {"correction": 1}, [], Path(tmp))
            self.assertEqual(queue["feedback"]["status"], "open")

    def test_improvement_failure(self):
        review = load(ADMIN / "improvement.py")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "unknown review item"):
                review.decide(Path(tmp), ["missing"], "fixed")
            self.assertFalse((Path(tmp) / "running.json").exists())


def test_gate():
    """A new skill and an expansion of an existing skill must both fail closed."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        skill = base / "demo/SKILL.md"
        skill.parent.mkdir()
        skills = {"demo": {"features": ["plugins"]}}
        good = "## 自主优化\n\n" + HEADER + "\n|---|---|---|---|---|---|\n| plugins | 纠正反馈 | 误报数 | 每次变更 | 复现后修改 | 新增误报 |"
        for doc, message in [("", "table"), (good[:good.index("|---")], "header"),
                             (good.replace("误报数", "TODO"), "观测指标"),
                             (good.replace("新增误报", ""), "回退条件")]:
            skill.write_text(doc, "utf8")
            with unittest.TestCase().assertRaisesRegex(ValueError, message):
                validate(base, skills)
        skill.write_text(good, "utf8")
        validate(base, skills)
        skills["demo"]["features"].append("extra")
        with unittest.TestCase().assertRaisesRegex(ValueError, "align"):
            validate(base, skills)
        skill.write_text(good + "\n| extra | 新反馈 | 误报数 | 每日检查 | 复现后修改 | 误报增加 |", "utf8")
        from unittest.mock import patch
        with unittest.TestCase().assertRaisesRegex(ValueError, "test_extra_success"):
            validate(base, skills)
        with patch.object(Cases, "test_extra_success", Cases.test_plugins_success, create=True):
            with unittest.TestCase().assertRaisesRegex(ValueError, "test_extra_failure"):
                validate(base, skills)


if __name__ == "__main__":
    sys.path.insert(0, str(ADMIN))
    catalog = json.loads((ROOT / "infra.json").read_text("utf8"))["skills"]
    registered = validate(BASE, catalog)
    test_gate()
    selected = set(sys.argv[1:] or catalog)
    if selected - catalog.keys():
        raise ValueError("Unknown skill")
    suite = unittest.TestSuite(Cases(f"test_{key}_{outcome}") for key, owner in registered.items()
                               if owner in selected for outcome in ("success", "failure"))
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise SystemExit("Missing or failed feature checks")
    print("PASS improvement requirements and", result.testsRun, "feature checks")
