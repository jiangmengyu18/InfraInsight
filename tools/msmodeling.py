"""Find or fetch TensorCast sources only for a task that needs them."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys


def git(directory, *args):
    return subprocess.run(["git", *args], cwd=directory, check=True, capture_output=True,
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never"),
                          timeout=180).stdout.decode("utf8").strip()


def prepare(source, dest):
    dest = dest.expanduser().resolve()
    created = not dest.exists()
    if created:
        dest.parent.mkdir(parents=True, exist_ok=True)
        git(dest.parent, "clone", "--", source, str(dest))
    if Path(git(dest, "rev-parse", "--show-toplevel")).resolve() != dest:
        raise ValueError("目标不是独立的 Git 仓库")
    origin = git(dest, "remote", "get-url", "origin")
    if origin.rstrip("/").removesuffix(".git") != source.rstrip("/").removesuffix(".git"):
        raise ValueError("来源与 infra.json 不一致，保留原目录")
    current = git(dest, "rev-parse", "HEAD")
    if created:
        return "cloned", current
    if git(dest, "status", "--porcelain"):
        return "local-changes", current
    branch = git(dest, "branch", "--show-current")
    if not branch:
        return "detached", current
    try:
        git(dest, "fetch", "--no-tags", "origin", "refs/heads/" + branch)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "fetch-failed", current
    target = git(dest, "rev-parse", "FETCH_HEAD")
    if current == target:
        return "current", current
    if git(dest, "merge-base", current, target) != current:
        return "local-commits", current
    if (git(dest, "status", "--porcelain") or git(dest, "rev-parse", "HEAD") != current
            or git(dest, "branch", "--show-current") != branch):
        raise ValueError("同步期间工作区已变化，请重新核对")
    git(dest, "merge", "--ff-only", "--no-overwrite-ignore", target)
    return "updated", git(dest, "rev-parse", "HEAD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, help="existing trusted checkout or desired clone path")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "infra.json"
    url = json.loads(manifest.read_text("utf8"))["upstreams"]["msModeling"]
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    dest = (args.path or home / "maintenance-state/sources/msModeling").expanduser().resolve()
    if not url.startswith("https://"):
        sys.exit("请检查 infra.json 中的上游 HTTPS 地址")
    try:
        state, rev = prepare(url, dest)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"msModeling 获取失败，请核对 Git、来源、权限和路径 · {type(exc).__name__} · {dest}")
    print(json.dumps(dict(status=state, path=str(dest), commit=rev), ensure_ascii=False))
    if state not in {"cloned", "updated", "current"}:
        sys.exit("保留本地版本，未确认上游最新。按任务的版本要求处理。")
