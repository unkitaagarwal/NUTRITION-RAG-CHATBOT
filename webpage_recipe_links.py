"""Find "Jump to Recipe" / outbound recipe links on teaser pages.

Many blogs (and mirrors like Payhip) show a short intro + a Jump To Recipe
button that points at the page that actually has ingredients/steps / JSON-LD.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse, urlunparse

_JUMP_TEXT_RE = re.compile(
    r"\b("
    r"jump\s*to\s*(the\s*)?recipe|"
    r"view\s*(the\s*)?recipe|"
    r"get\s*(the\s*)?recipe|"
    r"see\s*(the\s*)?(full\s*)?recipe|"
    r"full\s*recipe|"
    r"go\s*to\s*(the\s*)?recipe"
    r")\b",
    re.IGNORECASE,
)
_SKIP_HREF_RE = re.compile(r"^(#|javascript:|mailto:|tel:)", re.IGNORECASE)


def _same_host(a: str | None, b: str | None) -> bool:
    def norm(h: str | None) -> str:
        h = (h or "").lower()
        return h[4:] if h.startswith("www.") else h
    return bool(norm(a)) and norm(a) == norm(b)


def extract_jump_to_recipe_url(html: str, page_url: str) -> str | None:
    """Return an absolute URL for a Jump/View/Get Recipe link, or None.

    Prefers links that leave the current host (teaser/mirror → real recipe site).
    Same-host `#wprm-recipe`-style anchors are ignored — the caller already has
    that page's HTML.
    """
    if not html or not page_url:
        return None
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return None

    try:
        page = urlparse(page_url)
    except Exception:
        return None
    page_host = page.hostname

    soup = BeautifulSoup(html, "html.parser")
    external: list[str] = []
    same_host: list[str] = []

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or _SKIP_HREF_RE.match(href):
            continue
        text = " ".join((a.get_text(" ", strip=True) or "").split())
        href_words = href.replace("-", " ").replace("_", " ").replace("/", " ")
        if not (_JUMP_TEXT_RE.search(text) or _JUMP_TEXT_RE.search(href_words)):
            continue
        abs_url = urljoin(page_url, href)
        try:
            p = urlparse(abs_url)
        except Exception:
            continue
        if p.scheme not in ("http", "https") or not p.hostname:
            continue
        # Fragment-only navigation on the same page is not a new recipe doc.
        if _same_host(p.hostname, page_host) and (p.path or "/") == (page.path or "/"):
            continue
        cleaned = urlunparse((p.scheme, p.netloc, p.path, "", p.query, ""))
        if _same_host(p.hostname, page_host):
            same_host.append(cleaned)
        else:
            external.append(cleaned)

    for cand in external + same_host:
        return cand
    return None
