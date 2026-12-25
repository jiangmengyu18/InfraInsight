"""Opt-in per-file claims shared by windows using one InfraInsight checkout."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import hashlib, json, os, subprocess, sys, tempfile, time, zipfile


def owner():
    identity=os.getenv("CODEX_THREAD_ID")
    if not identity:
        raise ValueError("no active Codex thread")
    return hashlib.sha256(identity.encode()).hexdigest()


def claim_dir(root):
    return root/".git"/"infra-claims"


def path_for(root,name):
    rel=PurePosixPath(name)
    if (rel.is_absolute() or rel.as_posix()!=name or ".." in rel.parts or
            any(c in name for c in "\\:*?[]") or not name):
        raise ValueError("invalid repository path")
    target=root/name
    if target.resolve()!=target.absolute():
        raise ValueError("linked file or directory")
    return claim_dir(root)/(hashlib.sha256(name.casefold().encode()).hexdigest()+".json")


def read(path):
    return json.loads(path.read_text("utf8"))


def reserve(root,paths,who,git):
    if not paths:
        raise ValueError("provide explicit tracked paths")
    directory=claim_dir(root)
    directory.mkdir(exist_ok=True)
    acquired=[]
    try:
        for name in sorted(set(paths)):
            lock=path_for(root,name)
            if lock.exists():
                if read(lock)["owner"]!=who:
                    raise RuntimeError("reserved by another window: "+name)
                continue
            if git("ls-files","--",name)!=name or git("status","--porcelain","--",name):
                raise RuntimeError("untracked or already modified: "+name)
            base=git("rev-parse","HEAD:"+name)
            with lock.open("x",encoding="utf8") as stream:
                acquired.append(lock)
                json.dump(dict(owner=who,path=name,base=base,started=time.time()),stream)
    except BaseException:
        for lock in acquired:
            lock.unlink(missing_ok=True)
        raise


def owned(root,who):
    folder=claim_dir(root)
    result={}
    for p in folder.glob("*.json"):
        data=read(p)
        if data["owner"]==who and path_for(root,data["path"])==p:
            result[data["path"]]=data["base"]
    return result


def release(root,who,names):
    for name in names:
        p=path_for(root,name)
        if p.exists() and read(p)["owner"]==who:
            p.unlink()


def fingerprint(root,names):
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


@contextmanager
def publishing(root):
    directory=claim_dir(root)
    directory.mkdir(exist_ok=True)
    guard=directory/"publishing.lock"
    try:
        guard.touch(exist_ok=False)
    except FileExistsError:
        raise RuntimeError("another publisher active; check interrupted runs before retrying")
    try:
        yield
    finally:
        guard.unlink(missing_ok=True)


def check_base(root,git,claims):
    for name,base in claims.items():
        path_for(root,name)
        if git("rev-parse","HEAD:"+name)!=base:
            raise RuntimeError("changed since reservation: "+name)


def validate_snapshot(root,head,changes,cmd):
    """Build exactly the selected files on the recorded commit, without dirty siblings."""
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/"base.zip"
        checkout=Path(tmp)/"suite"
        subprocess.run(["git","archive","--format=zip","-o",str(archive),head],cwd=root,check=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(checkout)
        for name in changes:
            path_for(root,name)
            (checkout/name).write_bytes((root/name).read_bytes())
        subprocess.run([sys.executable,"-B",*cmd],cwd=checkout,check=True,timeout=300,
            env={**os.environ,"CODEX_HOME":str(Path(tmp)/"test-home"),"PYTHONUTF8":"1"})
