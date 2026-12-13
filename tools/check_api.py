"""Check canonical names, paths and ordered parameters; no third-party dependencies needed for stubs."""
import ast
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
registry = json.loads((ROOT / "common/api_registry.json").read_text())
errors = []
for row in registry:
    try:
        tree = ast.parse((ROOT / row["path"]).read_text())
        parts = row["name"].split(".")
        body = tree.body
        if len(parts) == 2:
            body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == parts[0])
        matches = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == parts[-1]]
        if len(matches) != 1:
            errors.append(f"{row['path']}:{row['name']} must have exactly one definition")
            continue
        fn = matches[0]
        actual = ", ".join(a.arg for a in fn.args.args)
        if (actual != row["args"] or fn.args.posonlyargs or fn.args.kwonlyargs
                or fn.args.vararg or fn.args.kwarg or fn.args.defaults):
            errors.append(f"{row['path']}:{row['name']} expected ({row['args']}); found ({actual})")
    except (FileNotFoundError, StopIteration, SyntaxError) as e:
        errors.append(f"{row['path']}:{row['name']} missing or invalid: {e}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"PASS: {len(registry)} API signatures match. Bodies and return values are NOT tested.")
