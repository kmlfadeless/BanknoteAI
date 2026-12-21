"""Who calls the website's /api/: the Android app (repository BanknoteAI-mobile, banknoteai/api.py) and the website's
own pages (templates and static scripts). No Flask here: `python tests/api_consumers.py <mobile checkout>` prints the
app's calls, read from its source, so the list in tests/fixtures/api/android_calls.json can be checked and renewed.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANDROID_CALLS = ROOT / "tests" / "fixtures" / "api" / "android_calls.json"
# Not built by the app: a saved photo's URL comes in the JSON ("photos" of a message, "url" of /api/photos) and the
# app loads it with its token (Api.image).
INDIRECT = [("GET", "/api/chat/<chat_id>/photos/<photo_id>")]


def _path(node: ast.expr, turn_action: str | None = None) -> str | None:
    """A path argument as a Flask rule: "/api/chat/{chat_id}/details" -> "/api/chat/<chat_id>/details"."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name):
                name = value.value.id
                if name == "action":
                    if turn_action is None:
                        return None
                    parts.append(turn_action)
                else:
                    parts.append(f"<{name}>")
            else:
                return None
        return "".join(parts)
    return None


def android_calls(source: str) -> list[tuple[str, str, str]]:
    """(method, path, Api method) of every call the app's Api class builds itself, sorted."""
    tree = ast.parse(source)
    api = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Api")
    turn_template = None
    calls = set()
    for method in (n for n in api.body if isinstance(n, ast.FunctionDef)):
        for call in (n for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            if call.func.attr == "_send" and len(call.args) >= 2 and method.name != "_turn":
                path = _path(call.args[1])
                if path is not None:
                    calls.add((call.args[0].value, path, method.name))
            elif call.func.attr == "_send" and method.name == "_turn":
                turn_template = call.args[1]
    for method in (n for n in api.body if isinstance(n, ast.FunctionDef)):
        for call in (n for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            if call.func.attr == "_turn" and len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
                calls.add(("POST", _path(turn_template, call.args[1].value), method.name))
    return sorted(calls)


def website_calls(app) -> list[tuple[str, str, str]]:
    """(method, rule, where) of every /api/ URL the website's pages use: the scripts' data-*url attributes
    (url_for in the templates), URLs written in the scripts, and saved photos shown as pictures."""
    rules = {r.endpoint: r for r in app.url_map.iter_rules()}
    found = set()
    for template in sorted((ROOT / "app" / "templates").glob("*.html")):
        text = template.read_text(encoding="utf-8")
        for endpoint in re.findall(r"data-[a-z-]*url=\"\{\{ ?url_for\('([a-z_.]+)'", text):
            rule = rules[endpoint]
            for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
                found.add((method, rule.rule, template.name))
        if re.search(r"<img[^>]+src=\"\{\{ ?photo\.(?:thumb_)?url", text):  # a saved photo, or its small version
            found.add(("GET", "/api/chat/<chat_id>/photos/<photo_id>", template.name))
    for script in sorted((ROOT / "app" / "static").glob("*.js")):
        text = script.read_text(encoding="utf-8")
        for path in re.findall(r"`(/api/[^`]+)`", text):
            found.add(("POST", re.sub(r"\$\{[^}]*?(\w+)\)?\}", r"<\1>", path).replace("<photo>", "<photo_id>"),
                       script.name))
    return sorted(found)


def load_android_calls() -> list[tuple[str, str, str]]:
    return [tuple(c) for c in json.loads(ANDROID_CALLS.read_text(encoding="utf-8"))["calls"]]


if __name__ == "__main__":
    mobile = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "BanknoteAI-mobile")
    calls = android_calls((mobile / "banknoteai" / "api.py").read_text(encoding="utf-8"))
    print(json.dumps({"source": "BanknoteAI-mobile banknoteai/api.py (class Api)", "calls": calls,
                      "indirect": INDIRECT}, indent=1))
