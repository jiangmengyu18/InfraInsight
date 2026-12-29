"""Exercise installation in throwaway homes and source updates with local Git fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys

import infra
from msmodeling import git, prepare


def invoke(home, *opts, success=True):
    proc = subprocess.run([sys.executable, "-B", infra.ROOT / "tools/infra.py", "setup", *opts],
                          cwd=home.parent, env=dict(os.environ, CODEX_HOME=str(home),
                          PYTHONUTF8="1", PIP_NO_INDEX="1", GIT_ALLOW_PROTOCOL="file"),
                          capture_output=True, encoding="utf8", timeout=240)
    if (proc.returncode == 0) != success:
        raise AssertionError(proc.stdout + proc.stderr)
    return proc.stdout + proc.stderr


def test_commands():
    page = (infra.ROOT / "README.md").read_text("utf8")
    brand = infra.homepage.project(infra.MANIFEST)
    clone = f"git clone {brand['repo']}.git"
    call = f"-B ./{brand['name']}/tools/infra.py setup"
    guide = (infra.ROOT / "docs/operations.md").read_text("utf8")
    agent = (infra.ROOT / "AGENTS.md").read_text("utf8")
    intro = page.split("## 一键安装\n", 1)[1].split("\n## ", 1)[0]
    assert intro.count("```") == 2 and intro.split("```")[1] == f"text\n帮我安装 {brand['repo']}\n"
    assert "[高级安装与配置](docs/operations.md#一键安装)" in intro
    assert not any(t in intro for t in ("git clone ", "tools/infra.py", "<summary><b>终端"))
    assert "docs/operations.md#一键安装" in agent and "## 一键安装\n" in guide
    assert f"{clone} && python3 {call}" in guide
    assert f"{clone}; if ($LASTEXITCODE -eq 0) {{ python {call} }}" in guide
    for url in infra.MANIFEST["upstreams"].values():
        assert url in guide
    assert "assets/masks/" not in page and ".html#mask" not in page
    assert "组合示例" not in page and "read/README.md" not in page
    assert "](#最近更新)" in page and "](CHANGELOG.md)" in page
    sections = [line[3:] for line in page.splitlines() if line.startswith("## ")]
    assert sections == ["一键安装", "技能速查", "模型图解", "每日巡检", "最近更新"]
    print("PASS one-line install, agent guide, PowerShell, POSIX and gallery")


def test_setup(tmp):
    home = tmp / "client home"
    home.mkdir()
    agent = home / "AGENTS.md"
    agent.write_bytes("保留原有指令\n".encode())
    config = home / "config.toml"
    before = b"[mcp_servers.mindie_agent]\nenabled = false\n"
    config.write_bytes(before)
    output = invoke(home)
    assert "本地安装完成" in output and "已禁用" in output
    for name in infra.SKILLS:
        assert (home / "skills" / name).resolve() == (infra.BASE / name).resolve()
    rules = agent.read_text("utf8")
    assert rules.startswith("保留原有指令") and rules.count("<!-- codex-plugin-maintenance:start -->") == 1
    assert config.read_bytes() == before and not (home / "automations").exists()
    assert not (home / "maintenance-state/sources").exists()
    stamp = agent.stat().st_mtime_ns
    assert "unchanged" in invoke(home)
    assert agent.stat().st_mtime_ns == stamp and config.read_bytes() == before

    partial = tmp / "partial"
    invoke(partial, "--skill", "inference-modeling")
    assert [p.name for p in (partial / "skills").iterdir()] == ["inference-modeling"]
    assert not (partial / "AGENTS.md").exists()
    conflict = tmp / "conflict"
    existing = conflict / "skills" / "ai-frontier"
    existing.mkdir(parents=True)
    assert "Existing independent installation" in invoke(conflict, success=False)
    assert list(existing.parent.iterdir()) == [existing] and not (conflict / "AGENTS.md").exists()
    malformed = tmp / "bad-rules"
    malformed.mkdir()
    (malformed / "AGENTS.md").write_text("<!-- codex-plugin-maintenance:start -->", "utf8")
    assert "conflicting markers" in invoke(malformed, success=False)
    assert not (malformed / "skills").exists()
    print("PASS full and repeat setup, selected skill, conflicts, disabled plugin and no model download")


def test_sources(tmp):
    origin = tmp / "upstream"
    origin.mkdir()
    git(origin, "init", "-b", "main")
    source = origin.as_uri()
    dest = tmp / "ms local"

    def commit(repo, value):
        (repo / "fixture").write_text(value, "utf8")
        git(repo, "add", "fixture")
        git(repo, "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
            "-c", "commit.gpgSign=false", "commit", "-m", value)
        return git(repo, "rev-parse", "HEAD")

    first = commit(origin, "first")
    assert prepare(source, dest) == ("cloned", first)
    assert prepare(source, dest) == ("current", first)
    second = commit(origin, "second")
    assert prepare(source, dest) == ("updated", second)
    (dest / "fixture").write_text("private", "utf8")
    assert prepare(source, dest) == ("local-changes", second)
    assert (dest / "fixture").read_text("utf8") == "private"
    local = commit(dest, "local")
    commit(origin, "upstream")
    assert prepare(source, dest) == ("local-commits", local)
    try:
        prepare((tmp / "other").as_uri(), dest)
    except ValueError:
        pass
    else:
        raise AssertionError("unexpected origin accepted")
    origin.rename(tmp / "unavailable")
    assert prepare(source, dest) == ("fetch-failed", local)
    print("PASS lazy clone, fast-forward, dirty and diverged checkouts, remote mismatch and offline fallback")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with TemporaryDirectory() as directory:
        test_commands()
        test_sources(Path(directory))
        test_setup(Path(directory))
