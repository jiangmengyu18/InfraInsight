"""Sync only the reviewed Skill checkout. No persistent credentials."""
import os, re, subprocess, sys, tempfile
from core import ROOT
from package import FILES, package
SKILL=ROOT
SUITE=(ROOT.parents[2]/"infra.json").is_file() if len(ROOT.parents)>2 else False
if SUITE:
    ROOT=ROOT.parents[2]

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True,encoding="utf8",
        env={**os.environ,"GIT_TERMINAL_PROMPT":"0","GCM_INTERACTIVE":"never"},timeout=120).strip()

def require(condition,reason):
    if not condition:
        raise SystemExit(reason)

def sync(action):
    require(action in ("pull","publish"),"choose pull or publish")
    require((ROOT/".git").is_dir(),"ZIP installation, Git sync disabled")
    branch=git("branch","--show-current")
    require(branch,"detached HEAD")
    if action=="publish":
        require(git("config","--local","--default","secondary","--get","maintenance.role")=="primary","pull only")
    allowed=set(FILES)
    if SUITE and action=="publish":
        require(git("rev-parse","--show-toplevel").replace(chr(92),"/").lower()==ROOT.as_posix().lower(),"wrong checkout")
        require(not git("ls-files","--others","--exclude-standard"),"review untracked files")
        allowed=set(git("ls-files",".agents/skills","tools/infra.py","infra.json","README.md","docs/operations.md").splitlines())
        changes=set(git("diff","--name-only").splitlines())
        require(changes<=allowed,"review unrelated or report changes")
        for rel in changes:
            f=ROOT/rel
            require(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(ROOT),"unsafe path")
            require(not re.search(rb"(?i)(?:[a-z]:[\\/]+users[\\/]|/(?:home|users|mnt)/[^/]+/|-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9]{25,}|bearer\s+[a-z0-9._-]{16,}|https?://[^/\s]+@)",f.read_bytes()),"review private data")
    publishing=action=="publish"
    if publishing:
        require(not git("diff","--cached","--name-only"),"review staged changes first")
        require(SUITE or set(git("ls-files").splitlines())<=allowed,"unexpected tracked files")
        require(SUITE or not git("ls-files","--others","--exclude-standard","--",":/",*[':!'+f for f in FILES]),"review new files first")
        with tempfile.TemporaryDirectory() as tmp:
            package(tmp)
        if not SUITE or changes:
            git_tests(changes if SUITE else set())
    urls=[git("remote","get-url",*opts,"--all","origin") for opts in ([],["--push"])]
    require(urls[0]==urls[1] and re.fullmatch(r"(?:https://github\.com/|git@github\.com:)[\w.-]+/[\w.-]+",urls[0]),"check GitHub origin")
    if not publishing:
        require(not git("status","--porcelain"),"local changes pending")
    ref="refs/heads/"+branch
    remote=git("ls-remote","--heads","origin",ref)
    if remote:
        git("fetch","--no-tags","origin",ref)
        if action=="pull":
            git("merge","--ff-only","FETCH_HEAD")
        else:
            git("merge-base","--is-ancestor","FETCH_HEAD","HEAD")
    else:
        require(not SUITE,"missing suite branch")
        require(action=="publish" and not git("ls-remote","--heads","origin"),"missing remote branch")
    if publishing:
        if SUITE:
            if changes:
                git("add","--",*sorted(changes))
        else:
            git("add","--",*FILES)
        if git("diff","--cached","--name-only"):
            git("commit","-m","Update portable maintenance skill and verified inventory")
        require(not git("status","--porcelain"),"changed during validation")
    head=git("rev-parse","HEAD")
    if not remote or remote.split()[0]!=head:
        if SUITE and publishing and remote:
            paths=set(git("diff","--name-only","FETCH_HEAD","HEAD").splitlines())
            require(paths<=allowed,"review pending commit before publishing")
        require(action=="publish","local commits pending, review before pulling")
        base="FETCH_HEAD..HEAD" if remote else "HEAD"
        require(len(git("rev-list",base).splitlines())==1,"review multiple unpublished commits")
        git("push","-u","origin","HEAD:"+ref)
    require(git("ls-remote","--heads","origin",ref).split()[0]==head,"remote verification failed")
    print("verified",branch,head)

def git_tests(changes):
    cmd=["tools/infra.py","verify"] if SUITE else ["tests/smoke_tests.py"]
    if SUITE and all(path.startswith(".agents/skills/") for path in changes):
        for name in sorted({path.split("/")[2] for path in changes}):
            cmd.extend(["--skill",name])
    subprocess.run([sys.executable,"-B",*cmd],cwd=ROOT,check=True,timeout=300)

if __name__=="__main__":
    sync(*sys.argv[1:])
