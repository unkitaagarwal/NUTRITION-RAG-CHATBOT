"""Instagram posts read WITHOUT a logged-in session, via the public embed.

Why this exists
---------------
The Instagram photo-post path (app._try_instagram_photo_post_fast_path) reads a
/p/ post with instaloader, which needs working session cookies. When Instagram
rejects them ("cookie session not accepted (stale/flagged)") the photo path is
skipped, the link falls through to the video pipeline, and yt-dlp correctly
answers "There is no video in this post" -> HTTP 400. Every photo post failed
until someone refreshed the cookies.

https://www.instagram.com/p/<shortcode>/embed/captioned/ is the page Instagram
serves inside third-party <iframe> embeds, so it is public by design. It ships
the post as JSON ("contextJSON": gql_data.shortcode_media — same shape as the
old GraphQL API: __typename, is_video, display_url, edge_sidecar_to_children,
edge_media_to_caption) and, as a fallback, as plain markup (.Caption,
img.EmbeddedMediaImage).

No app.py imports, so this is unit-testable on its own.
"""
from __future__ import annotations

import json
import re
import time

import requests
from bs4 import BeautifulSoup

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    # The embed is loaded inside an <iframe> on someone else's page.
    "Sec-Fetch-Dest": "iframe",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "cross-site",
    "Upgrade-Insecure-Requests": "1",
}

_CONTEXT_JSON_RE = re.compile(r'"contextJSON":"((?:[^"\\]|\\.)*)"')
_SHORTCODE_RE = re.compile(r"^[A-Za-z0-9_-]{5,40}$")


def embed_url(shortcode: str) -> str:
    return f"https://www.instagram.com/p/{shortcode}/embed/captioned/"


def _media_from_context(html: str) -> dict | None:
    """gql_data.shortcode_media from the embed's (double-encoded) contextJSON."""
    for m in _CONTEXT_JSON_RE.finditer(html or ""):
        try:
            ctx = json.loads(json.loads('"' + m.group(1) + '"'))
        except Exception:
            continue
        media = ((ctx or {}).get("gql_data") or {}).get("shortcode_media")
        if isinstance(media, dict):
            return media
    return None


def parse_embed(html: str) -> dict | None:
    """{'typename','is_video','image_urls','caption','owner','has_video_children'} or None.

    is_video is True for a video/reel post (the caller leaves those to the
    video pipeline). image_urls holds only the PHOTO slides of a carousel.
    Returns None for a page that carries no post (removed, private, blocked).
    """
    if not html:
        return None
    media = _media_from_context(html)
    if media:
        typename = str(media.get("__typename") or "")
        is_video = bool(media.get("is_video"))
        images: list[str] = []
        has_video_children = False
        children = ((media.get("edge_sidecar_to_children") or {}).get("edges")) or []
        if children:
            for edge in children:
                node = (edge or {}).get("node") or {}
                if node.get("is_video"):
                    has_video_children = True
                elif node.get("display_url"):
                    images.append(node["display_url"])
        elif not is_video and media.get("display_url"):
            images.append(media["display_url"])
        cap_edges = ((media.get("edge_media_to_caption") or {}).get("edges")) or []
        caption = str((((cap_edges[0] if cap_edges else {}) or {}).get("node") or {}).get("text") or "")
        return {
            "typename": typename,
            "is_video": is_video,
            "image_urls": list(dict.fromkeys(images)),
            "caption": _clean_caption(caption),
            "owner": str((media.get("owner") or {}).get("username") or ""),
            "has_video_children": has_video_children,
        }

    # Markup fallback (older/simpler embed without contextJSON).
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None
    images = [img.get("src") for img in soup.select("img.EmbeddedMediaImage") if img.get("src")]
    owner, caption = "", ""
    cap = soup.select_one(".Caption")
    if cap is not None:
        user = cap.select_one(".CaptionUsername")
        owner = user.get_text(strip=True) if user else ""
        for junk in cap.select(".CaptionUsername, .CaptionComments"):
            junk.decompose()
        for br in cap.find_all("br"):
            br.replace_with("\n")
        caption = _clean_caption(cap.get_text())
    is_video = bool(soup.select_one("video, .EmbeddedMediaVideo, [data-media-type='GraphVideo']")) \
        or "EmbedVideo" in html
    if not images and not caption:
        return None
    return {
        "typename": "GraphVideo" if is_video and not images else "GraphImage",
        "is_video": is_video and not images,
        "image_urls": list(dict.fromkeys(images)),
        "caption": caption,
        "owner": owner,
        "has_video_children": False,
    }


def _clean_caption(text: str) -> str:
    # Instagram pads captions with U+2060 WORD JOINER (invisible) around line breaks.
    text = (text or "").replace("⁠", "").replace("​", "").replace("\r", "")
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch_instagram_embed_post(
    shortcode: str,
    *,
    proxy: str | None = None,
    proxy_first: bool = False,
    timeout: float = 8.0,
    budget_sec: float = 10.0,
    log=print,
) -> dict | None:
    """Fetch + parse the public embed for a post. Cookie-less on purpose: the
    embed is public, and a rejected session cookie is why we are here at all.
    Direct first, then `proxy` (reversed with proxy_first)."""
    if not shortcode or not _SHORTCODE_RE.match(shortcode):
        return None
    t0 = time.time()
    proxy_cfg = {"http": proxy, "https": proxy} if proxy else None
    routes = [None] + ([proxy_cfg] if proxy_cfg else [])
    if proxy_first:
        routes.reverse()
    for proxies in routes:
        left = budget_sec - (time.time() - t0)
        if left <= 1:
            break
        how = "proxy" if proxies else "direct"
        try:
            resp = requests.get(embed_url(shortcode), headers=_HEADERS, timeout=min(timeout, left),
                                proxies=proxies, allow_redirects=True)
        except requests.exceptions.RequestException as e:
            log(f"[ig-embed] {how} fetch failed: {str(e)[:140]}")
            continue
        if resp.status_code != 200 or "/accounts/login" in (resp.url or ""):
            log(f"[ig-embed] {how} fetch refused: HTTP {resp.status_code} {str(resp.url)[:80]}")
            continue
        post = parse_embed(resp.text)
        if post:
            log(f"[ig-embed] {how}: {post['typename'] or 'post'}, {len(post['image_urls'])} image(s), "
                f"caption {len(post['caption'])} chars in {time.time() - t0:.2f}s")
            return post
        log(f"[ig-embed] {how}: embed page had no post data ({len(resp.text)} bytes)")
    return None
