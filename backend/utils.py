from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from typing import Iterable, List
from urllib.parse import urlparse


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_ms() -> int:
    return int(time.time() * 1000)


def vendor_id_from_domain(domain: str) -> str:
    clean = domain.lower().removeprefix("www.")
    return re.sub(r"[^a-z0-9]+", "_", clean).strip("_")


def vendor_id_from_name(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if clean:
        return clean
    return "vendor_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]


def domain_from_url(url: str) -> str:
    try:
        return urlparse(url).hostname.removeprefix("www.")  # type: ignore[union-attr]
    except Exception:
        return ""


def dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        clean = (item or "").strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))
