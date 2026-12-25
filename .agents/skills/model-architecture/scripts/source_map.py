"""Content-keyed, local Python symbol index. Never execute source files."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

scripts=Path(__file__).resolve().parents[2]/"codex-plugin-maintenance/scripts"
cache=None
if (scripts/"quality.py").is_file():
    sys.path.insert(0,str(scripts))
    try:
        import quality as cache
    except ImportError:
        pass


def symbols(raw):
    return [[n.name,n.lineno,n.end_lineno] for n in ast.walk(ast.parse(raw))
            if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--symbol",help="case-insensitive substring")
    p.add_argument("--limit",type=int)
    p.add_argument("--stats",action="store_true")
    p.add_argument("--no-cache",action="store_true")
    args=p.parse_args()
    if args.limit is not None and args.limit<1:
        p.error("positive limit required")
    root=args.source.resolve()
    if not root.exists():
        sys.exit("Source not found")
    stats=dict(files=0,eligible=0,hits=0,parsed=0,errors=0,emitted=0,cache_errors=0)
    begin=time.perf_counter()
    use=cache and not args.no_cache and not os.getenv("INFRA_NO_CACHE")
    project=str(root if root.is_dir() else root.parent)
    tool=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+sys.implementation.cache_tag
    for path in sorted(root.rglob("*.py")) if root.is_dir() else [root]:
        if any(x in {".venv",".git","node_modules"} for x in path.parts) or path.is_symlink():
            continue
        try:
            raw=path.read_bytes()
            stats["files"]+=1
            rows=None
            eligible=use and len(raw)>=16384
            if eligible:
                stats["eligible"]+=1
                scope=dict(project=project,
                           revision=hashlib.sha256(raw).hexdigest(),tool=tool)
                try:
                    hit=cache.share("symbols",scope)
                    if hit["hit"]:
                        rows=hit["value"]["symbols"]
                        stats["hits"]+=1
                except (ValueError,OSError,KeyError):
                    stats["cache_errors"]+=1
            if rows is None:
                rows=symbols(raw)
                stats["parsed"]+=1
                if eligible:
                    try:
                        cache.share("symbols",scope,{"symbols":rows})
                    except (OSError,ValueError):
                        stats["cache_errors"]+=1
        except (OSError,SyntaxError,UnicodeError,ValueError) as exc:
            stats["errors"]+=1
            print(path.name,exc,file=sys.stderr)
            continue
        for name,start,end in rows:
            if args.symbol and args.symbol.casefold() not in name.casefold():
                continue
            print(json.dumps(dict(file=str(path.relative_to(root) if root.is_dir() else path.name),
                                  symbol=name,start=start,end=end)))
            stats["emitted"]+=1
            if args.limit and stats["emitted"]>=args.limit:
                break
        if args.limit and stats["emitted"]>=args.limit:
            break
    stats["elapsed_ms"]=round((time.perf_counter()-begin)*1000,2)
    if args.stats:
        print(json.dumps(stats),file=sys.stderr)
    if use and stats["eligible"]:
        try:
            cache.log_index(stats)
        except OSError:
            pass


if __name__=="__main__":
    main()
