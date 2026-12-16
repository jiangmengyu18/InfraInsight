"""Index Python definitions without executing model code."""
import ast
import json
import sys
import tokenize
from pathlib import Path

root = Path(sys.argv[1])
if not root.exists():
    sys.exit("Source not found")
for path in sorted(root.rglob("*.py")) if root.is_dir() else [root]:
    if any(x in {".venv", ".git", "node_modules"} for x in path.parts):
        continue
    try:
        with tokenize.open(path) as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, UnicodeError) as exc:
        print(path.name, exc, file=sys.stderr)
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            print(json.dumps(dict(file=str(path.relative_to(root) if root.is_dir() else path.name),
                                  symbol=node.name, start=node.lineno, end=node.end_lineno)))
