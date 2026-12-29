"""One-command local setup. Host plugin restoration and scheduling belong to the agent."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tomllib
import venv


def python_for_checks(home, names):
    if "server-management" not in names:
        return sys.executable
    try:
        import yaml
        if callable(yaml.safe_load):
            return sys.executable
    except ImportError:
        pass
    # Leave system Python (including externally managed distributions) alone.
    env = home / "maintenance-state" / "infra-verify" / f"py{sys.version_info.major}{sys.version_info.minor}"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("创建隔离验证环境", env, flush=True)
        venv.EnvBuilder(with_pip=True).create(env)
    probe = [python, "-B", "-c", "from yaml import safe_load"]
    if subprocess.run(probe, capture_output=True).returncode:
        subprocess.run([python, "-m", "pip", "install", "--only-binary=:all:", "PyYAML"], check=True)
        subprocess.run(probe, check=True)
    return python


def host_status(home):
    """Only report local evidence. A configured client may not have loaded an extension."""
    path = home / "config.toml"
    try:
        config = tomllib.loads(path.read_text("utf-8-sig")) if path.exists() else {}
        servers = config.get("mcp_servers", {})
        mindie = [servers[k].get("enabled", True) for k in ("mindie_agent", "mindie-agent") if k in servers]
        cli = shutil.which("mindie-agent") or shutil.which("mindie")
        print("MindIE-Agent · CLI", "可见" if cli else "未发现", "· MCP",
              "已配置" if any(mindie) else "已禁用" if mindie else "未发现")
        source = home / "maintenance-state/cannbot-source"
        profiles = [chip for chip in ("ascend910", "ascend950")
                    if (source / "sets" / chip / ".cannbot/ops-direct-invoke.json").is_file()]
        print("CANNBot · 直调配置", "、".join(profiles) or "未发现")
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        print("插件配置待核实", type(exc).__name__)
    print("待客户端核验 · 插件安装与实际调用、已授权的定时任务。见 docs/operations.md")


def setup(root, home, skills, selected, install):
    names = list(dict.fromkeys(selected or skills))
    full = set(names) == set(skills)
    home = home.resolve()
    print("目标目录", home / "skills", flush=True)
    install(names, home, False)
    env = dict(os.environ, CODEX_HOME=str(home), PYTHONUTF8="1")
    rules = root / ".agents/skills/codex-plugin-maintenance/scripts/rules.py"

    def routing(*options):
        return subprocess.check_output([sys.executable, "-B", rules, *options],
                                       env=env, cwd=root, encoding="utf8").strip()

    if full:
        print("全局协同规则预检", routing())
    python = python_for_checks(home, names)
    print("验证解释器", python, flush=True)
    args = [arg for name in names for arg in ("--skill", name)]
    subprocess.run([python, "-B", root / "tools/infra.py", "verify", *args],
                   env=env, cwd=root, check=True)
    install(names, home, True)
    if full:
        print("全局协同规则", routing("--apply"))
        if routing() != "unchanged":
            raise RuntimeError("请核对全局规则写入结果")
    else:
        print("按需安装，保留现有全局规则")
    for name in names:
        if (home / "skills" / name).resolve() != (root / ".agents/skills" / name).resolve():
            raise RuntimeError("链接复核失败 " + name)
        print("已链接 · 离线验证通过", skills[name]["title"])
    if "inference-modeling" in names:
        print("msModeling · 使用 TensorCast 时按需获取")
    if full:
        host_status(home)
    print(f"本地安装完成 · {len(names)} 项技能。保留仓库，重新加载技能后使用。")
