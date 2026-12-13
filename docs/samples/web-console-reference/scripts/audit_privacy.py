#!/usr/bin/env python3
"""Automated privacy & zero-credential audit for samples/web-console-reference.

1. Recursively scans all archived JSON files for credential keys, tokens, JWTs,
   emails, phone numbers, and non-placeholder player/guild/account identifiers.
2. Runs macOS Apple Vision OCR (VNRecognizeTextRequest, Accurate, zh-Hans + en-US)
   over every archived .webp screenshot when capture_viewport binary is provided,
   verifying zero unexpected personal identifiers or URL bars remain visible.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT.parent / "assets" / "issue-15"

FORBIDDEN_KEYS = {
    "token",
    "accesstoken",
    "refreshtoken",
    "cookie",
    "authorization",
    "password",
    "bindticket",
    "secret",
    "phone",
    "email",
}

TOKEN_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._-]+", re.I),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    re.compile(r"\b1[3-9]\d{9}\b"),
]

ALLOWED_PLACEHOLDER_PREFIXES = (
    "深海开拓者",
    "海风猎手_",
    "沧澜同盟",
    "潮汐同盟_",
    "101服",
    "10001",
    "uid_",
    "guild_",
    "peer_",
    "local_",
    "pet_seed_",
    "chat_cur_",
    "msg_",
)


def scan_json_node(node, file_label: str, path: str, issues: list[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            cur = f"{path}.{k}" if path else k
            if k.lower() in FORBIDDEN_KEYS:
                issues.append(f"[{file_label}] Forbidden key at {cur}")
            if isinstance(v, str):
                for pat in TOKEN_PATTERNS:
                    if pat.search(v) and "example.local" not in v and "13800000000" not in v:
                        issues.append(f"[{file_label}] Token/PII pattern matched at {cur}")
                if k in ("nickname", "nickName", "playerName", "guildName", "ownerGuildName", "username"):
                    if v and v not in ("-", "无", "未同步", "未知") and not v.startswith(ALLOWED_PLACEHOLDER_PREFIXES):
                        issues.append(f"[{file_label}] Unredacted identity field {cur}")
            scan_json_node(v, file_label, cur, issues)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            scan_json_node(item, file_label, f"{path}[{idx}]", issues)


def main() -> int:
    issues: list[str] = []
    json_files = sorted(ROOT.rglob("*.json"))
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        scan_json_node(data, str(jf.relative_to(ROOT)), "", issues)

    print(f"Audited {len(json_files)} JSON files -> issues={len(issues)}")
    for iss in issues:
        print("  ISSUE:", iss)

    ocr_bin = sys.argv[1] if len(sys.argv) > 1 else None
    if ocr_bin and Path(ocr_bin).is_file() and ASSETS_DIR.is_dir():
        webps = sorted(ASSETS_DIR.glob("*.webp"))
        ocr_summary = []
        for wp in webps:
            out = json.loads(subprocess.check_output([ocr_bin, "--ocr", str(wp)], text=True))
            joined = "\n".join(out.get("lines", []))
            for pat in TOKEN_PATTERNS:
                if pat.search(joined):
                    issues.append(f"[OCR:{wp.name}] Matched token/email/phone pattern")
            if "aigame360.com/game-config/" in joined or "https://" in joined:
                issues.append(f"[OCR:{wp.name}] Browser address bar URL leaked into viewport crop")
            ocr_summary.append((wp.name, out["width"], out["height"], out["lineCount"]))
        print(f"Audited {len(webps)} WebP screenshots via Vision OCR -> total issues={len(issues)}")
        for name, w, h, lc in ocr_summary:
            print(f"  [OK] {name}: {w}x{h}px, {lc} OCR lines")

    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
