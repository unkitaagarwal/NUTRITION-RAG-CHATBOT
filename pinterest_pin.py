"""Pinterest pin helpers for /extract-recipe.

A pin.it / pinterest.com/pin/<id>/ page is usually a thin card (title + image +
tags). The real recipe lives on the outbound destination URL, exposed as:

  - <meta property="og:see_also" content="...">
  - <meta property|name="pinterestapp:source" content="...">
  - JSON `"link":"https://..."` in the pin payload

These helpers are network-free so they can be unit-tested without importing app.py.
"""

from __future__ import annotations

import html as html_lib
import json
import re
from urllib.parse import urlparse, urlunparse

_PINTEREST_HOSTS = {
    "pinterest.com",
    "www.pinterest.com",
    "pin.it",
    "www.pin.it",
}
_PIN_PATH_RE = re.compile(r"^/pin/(\d+)(?:/|$)", re.IGNORECASE)
_JSON_LINK_RE = re.compile(
    r'"link"\s*:\s*"(https?:\\?/\\?/[^"]+)"',
    re.IGNORECASE,
)
_META_DEST_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:see_also|pinterestapp:source)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_META_DEST_RE_ALT = re.compile(
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:see_also|pinterestapp:source)["\']',
    re.IGNORECASE,
)


def is_pinterest_host(host: str | None) -> bool:
    host = (host or "").lower().strip(".")
    if not host:
        return False
    if host in _PINTEREST_HOSTS or host.endswith(".pinterest.com"):
        return True
    # Country TLDs: pinterest.co.uk, pinterest.ca, www.pinterest.de, ...
    return host == "pinterest" or host.startswith("pinterest.") or ".pinterest." in host


def is_pinterest_pin_url(url: str) -> bool:
    """True for pinterest.com/pin/<id>/... (not boards, search, or pin.it stubs)."""
    try:
        p = urlparse(url or "")
    except Exception:
        return False
    if not is_pinterest_host(p.hostname):
        return False
    return bool(_PIN_PATH_RE.match(p.path or ""))


def canonical_pinterest_pin_url(url: str) -> str | None:
    """Normalize invite/sent/share pin URLs to https://www.pinterest.com/pin/<id>/."""
    try:
        p = urlparse(url or "")
    except Exception:
        return None
    if not is_pinterest_host(p.hostname):
        return None
    m = _PIN_PATH_RE.match(p.path or "")
    if not m:
        return None
    return f"https://www.pinterest.com/pin/{m.group(1)}/"


def _unescape_url(value: str) -> str:
    value = html_lib.unescape((value or "").strip())
    # JSON strings in the page often escape slashes and query ampersands.
    try:
        value = json.loads(f'"{value}"')
    except Exception:
        value = (
            value.replace("\\/", "/")
            .replace("\\u0026", "&")
            .replace("\\u003d", "=")
            .replace("\\u003f", "?")
        )
    return value.strip()


def _usable_destination(url: str, *, pin_url: str | None = None) -> str | None:
    url = _unescape_url(url)
    if not url or not url.lower().startswith(("http://", "https://")):
        return None
    try:
        p = urlparse(url)
    except Exception:
        return None
    host = (p.hostname or "").lower()
    if not host or is_pinterest_host(host):
        return None
    if "pinimg.com" in host or "pinterestimg.com" in host:
        return None
    # Drop fragment; keep query (recipe sites sometimes need it) — caller may
    # strip tracking params with the shared app helper.
    cleaned = urlunparse((p.scheme, p.netloc, p.path, p.params, p.query, ""))
    if pin_url and cleaned.rstrip("/") == pin_url.rstrip("/"):
        return None
    return cleaned


def extract_pinterest_destination_url(html: str, *, pin_url: str | None = None) -> str | None:
    """Best-effort outbound recipe URL from a Pinterest pin HTML document."""
    if not html:
        return None

    for rx in (_META_DEST_RE, _META_DEST_RE_ALT):
        for m in rx.finditer(html):
            dest = _usable_destination(m.group(1), pin_url=pin_url)
            if dest:
                return dest

    # Prefer BeautifulSoup when available (attribute order / quoting variants).
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for attrs in (
            {"property": "og:see_also"},
            {"property": "pinterestapp:source"},
            {"name": "pinterestapp:source"},
        ):
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                dest = _usable_destination(tag["content"], pin_url=pin_url)
                if dest:
                    return dest
    except Exception:
        pass

    for m in _JSON_LINK_RE.finditer(html):
        dest = _usable_destination(m.group(1), pin_url=pin_url)
        if dest:
            return dest

    return None
