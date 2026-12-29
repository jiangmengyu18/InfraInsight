"""Deterministic, allowlisted ZIP. Keep three previous releases."""
from core import ROOT,write
from pathlib import Path
import hashlib,zipfile,io,re,sys
FILES=(".gitignore .gitattributes README.md scripts/sync.py scripts/coordination.py scripts/quality.py references/quality.md SKILL.md inventory.md manifest.json versions.lock.json CHANGELOG.md references/management.md scripts/efficiency.py scripts/improvement.py scripts/cannbot.py references/cannbot.md "
       "references/routing.md references/compatibility.md references/troubleshooting.md "
       "scripts/core.py scripts/delta.py scripts/verify.py scripts/bootstrap.py scripts/update.py scripts/mindie_channels.py "
       "scripts/rules.py scripts/package.py scripts/rollback.py tests/smoke_tests.py").split()

def package(out,root=ROOT):
    name="codex-plugin-maintenance"
    out=Path(out).resolve()
    if out.is_relative_to(root.resolve()):
        raise ValueError("output must be outside skill")
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        for rel in sorted(FILES):
            f=root/rel
            if f.is_symlink() or not f.resolve().is_relative_to(root.resolve()):
                raise ValueError(rel)
            data=f.read_bytes()
            if re.search(rb"(?i)(?:github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9]{25,}|https?://[^/\s]+@|[a-z]:[\\/]+users[\\/]|/(?:home|users)/[^/]+/|-----BEGIN [A-Z ]*PRIVATE KEY|sk-[a-z0-9_-]{25,}|bearer\s+[a-z0-9._-]{16,})",data):
                raise ValueError("private data suspected "+rel)
            z.writestr(zipfile.ZipInfo(name+"/"+rel),data,compress_type=zipfile.ZIP_DEFLATED)
    raw=stream.getvalue()
    digest=hashlib.sha256(raw).hexdigest()
    target=out/(name+"-latest.zip")
    if target.exists() and target.read_bytes()!=raw:
        prev=target.read_bytes()
        with zipfile.ZipFile(io.BytesIO(prev)) as z:
            if z.testzip() or name+"/SKILL.md" not in z.namelist():
                raise ValueError("review previous archive")
        write(out/(name+"-prev-"+hashlib.sha256(prev).hexdigest()[:16]+".zip"),prev)
    if not target.exists() or target.read_bytes()!=raw:
        write(target,raw)
    with zipfile.ZipFile(target) as z:
        if z.testzip() or any(z.read(name+"/"+f)!=(root/f).read_bytes() for f in FILES):
            raise ValueError("archive mismatch")
    check=target.with_suffix(".zip.sha256")
    line=(digest+"  "+target.name+"\n").encode()
    if not check.exists() or check.read_bytes()!=line:
        write(check,line)
    for f in sorted(out.glob(name+"-prev-*.zip"),key=lambda f:f.stat().st_mtime_ns,reverse=True)[3:]:
        if not f.is_symlink() and f.stem==name+"-prev-"+hashlib.sha256(f.read_bytes()).hexdigest()[:16]:
            f.unlink()
    return digest

if __name__=="__main__":
    print(package(sys.argv[1]))
