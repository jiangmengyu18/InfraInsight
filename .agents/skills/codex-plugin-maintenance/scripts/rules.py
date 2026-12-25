from core import HOME,ROOT,STATE,write
import sys, time

def sync(home=HOME,state=STATE,apply=False):
    target=home/"AGENTS.override.md"
    if not target.exists() or not target.stat().st_size:
        target=home/"AGENTS.md"
    if target.is_symlink():
        raise ValueError("review symlink")
    raw=target.read_bytes() if target.exists() else b""
    text=raw.decode("utf8")
    block=(ROOT/"references/routing.md").read_text("utf8").strip()
    start,end=block.splitlines()[0],block.splitlines()[-1]
    if start in text or end in text:
        if text.count(start)!=1 or text.count(end)!=1 or text.index(end)<text.index(start):
            raise ValueError("conflicting markers")
        new=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        new=text+("\n\n" if text else "")+block+"\n"
    if new==text:
        return "unchanged"
    if apply:
        write(state/"backups"/str(time.time_ns())/target.name,raw)
        if (target.read_bytes() if target.exists() else b"")!=raw:
            raise RuntimeError("concurrent edit")
        write(target,new.encode())
    return "updated" if apply else "planned"

if __name__=="__main__":
    print(sync(apply="--apply" in sys.argv))
