"""Postman collection -> normalized tool specs.

The concrete scenario in the task is *a PayPal Postman collection with 50+ API
calls*. This module ingests a genuine Postman v2.1 collection export and flattens
its (possibly nested) request folders into the same flat tool-spec schema our
bundled catalog uses. That means the system can be pointed at the real PayPal
collection -- or any Postman collection from any service -- with no code changes,
which is the whole point of the "scale to 500 tools from various services" ask.

We deliberately keep this dependency-free (stdlib only).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    return text.strip("_") or "tool"


def _join_url(url: Any) -> str:
    """Postman stores URL as either a raw string or a structured object."""
    if isinstance(url, str):
        return url
    if isinstance(url, dict):
        if url.get("raw"):
            return url["raw"]
        host = ".".join(url.get("host", [])) if isinstance(url.get("host"), list) else url.get("host", "")
        path = "/".join(url.get("path", [])) if isinstance(url.get("path"), list) else url.get("path", "")
        return f"{host}/{path}".strip("/")
    return ""


def _path_only(raw_url: str) -> str:
    """Strip protocol/host/query, keep the API path, normalize {{var}} -> {var}."""
    url = re.sub(r"^\{\{[^}]+\}\}", "", raw_url)  # leading {{baseUrl}}
    url = re.sub(r"https?://[^/]+", "", url)
    url = url.split("?")[0]
    url = re.sub(r"\{\{([^}]+)\}\}", r"{\1}", url)
    if not url.startswith("/"):
        url = "/" + url
    return url


def _extract_params(request: dict) -> list[dict]:
    params: list[dict] = []
    url = request.get("url", {})

    # path variables
    if isinstance(url, dict):
        for v in url.get("variable", []) or []:
            params.append({"name": v.get("key", ""), "in": "path", "type": "string",
                           "required": True, "description": v.get("description", "")})
        for q in url.get("query", []) or []:
            params.append({"name": q.get("key", ""), "in": "query", "type": "string",
                           "required": False, "description": q.get("description", "")})

    # body fields (best-effort: parse JSON body and expose top-level keys)
    body = request.get("body", {})
    if isinstance(body, dict) and body.get("mode") == "raw" and body.get("raw"):
        try:
            parsed = json.loads(body["raw"])
            if isinstance(parsed, dict):
                for key in parsed:
                    params.append({"name": key, "in": "body", "type": "string",
                                   "required": False, "description": ""})
        except (json.JSONDecodeError, TypeError):
            pass
    return params


def parse_collection(path: str | Path, service: str | None = None) -> list[dict]:
    """Return a flat list of tool specs from a Postman collection file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    info = data.get("info", {})
    service = service or _slug(info.get("name", "service"))
    tools: list[dict] = []

    def walk(items: list[dict], folder_path: list[str]):
        for item in items:
            if "item" in item:  # a folder
                walk(item["item"], folder_path + [item.get("name", "")])
            elif "request" in item:  # a request == a tool
                req = item["request"]
                if isinstance(req, str):
                    req = {"method": "GET", "url": req}
                raw_url = _join_url(req.get("url", ""))
                domain = _slug(folder_path[-1]) if folder_path else service
                name = _slug(item.get("name", raw_url))
                desc = (req.get("description") or item.get("name", "")) if isinstance(req.get("description"), str) else item.get("name", "")
                tools.append({
                    "id": f"{domain}.{name}",
                    "name": name,
                    "domain": domain,
                    "service": service,
                    "method": (req.get("method") or "GET").upper(),
                    "path": _path_only(raw_url),
                    "summary": item.get("name", name),
                    "description": desc or item.get("name", name),
                    "parameters": _extract_params(req),
                    "returns": "",
                    "tags": [t for t in [domain] + folder_path if t],
                })

    walk(data.get("item", []), [])
    return tools


if __name__ == "__main__":  # tiny CLI: python -m agent.postman <collection.json>
    import sys

    specs = parse_collection(sys.argv[1])
    print(f"Parsed {len(specs)} tools")
    for s in specs[:10]:
        print(f"  {s['method']:6} {s['path']:45} -> {s['id']}")
