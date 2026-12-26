"""Facebook PHOTO posts (recipe cards / multi-recipe roundups).

Why this exists
---------------
A share link such as https://www.facebook.com/share/1DoxNn7tJb/ can point at a
photo, not a video:

    /share/<id>/  ->  /photo.php?fbid=<id>&set=a.<album>&type=3

From a datacenter IP Facebook answers that with a login wall:

    /login/?next=https%3A%2F%2Fwww.facebook.com%2Fphoto.php%3Ffbid%3D...

yt-dlp has no extractor for either URL, so the import died with
"Unsupported URL: https://www.facebook.com/login/?next=...".

This module (no app.py imports, so it is unit-testable on its own):
  * recovers the real target from a login wall's ?next= parameter,
  * recognises Facebook photo URLs and builds one canonical form,
  * reads the post's caption + image(s) without a video download, from
      1. the photo page itself (embedded JSON: full caption, 1200px image), and
      2. Facebook's public embed plugin (/plugins/post.php), which is served
         logged-out by design and is the fallback when the page is walled.

app.py turns the caption + images into recipes (several per post when the post
is a roundup) with the same vision+caption LLM call used for Instagram photo
posts.
"""
from __future__ import annotations

import json
import re
import time
from urllib.parse import parse_qs, parse_qsl, quote, urlencode, urlparse

import requests
from bs4 import BeautifulSoup

_FB_HOSTS = {"facebook.com", "www.facebook.com", "m.facebook.com", "web.facebook.com",
             "mbasic.facebook.com", "touch.facebook.com"}

# Paths that are a wall, not content (kept in sync with app._DEAD_END_PATH_PREFIXES).
_WALL_PREFIXES = (
    "/login", "/checkpoint", "/consent", "/privacy", "/recover", "/help",
    "/policies", "/terms", "/unsupportedbrowser", "/device-based",
)

# set=a.<album> | pcb.<post> | gm.<group post> | pb.<page> ...
_SET_TOKEN_RE = re.compile(r"^(?:a|pcb|gm|pb|g|ms|oa|t|ecnf)\.[\w.\-]+$", re.I)
_PHOTO_PHP_RE = re.compile(r"^/photo(?:\.php)?/?$", re.I)
# /<page>/photos/<slug-or-set>/<fbid>/  and  /<page>/photos/<fbid>/
_PAGE_PHOTOS_RE = re.compile(r"^/(?:[^/]+/)?photos/(?:(?P<mid>[^/]+)/)?(?P<fbid>\d{6,})/?$", re.I)

# Query params that IDENTIFY a Facebook object. Everything else (mibextid, rdid,
# share_url, type, __tn__, _fb_noscript ...) describes the share event.
_FB_IDENTITY_PARAMS = ("fbid", "set", "story_fbid", "id", "v", "multi_permalinks")

_NAV_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    # Facebook serves the logged-out photo page to top-level browser navigations;
    # requests without these fetch-metadata headers are far likelier to be walled.
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
}


def is_facebook_host(host: str | None) -> bool:
    host = (host or "").lower()
    return host in _FB_HOSTS or host.endswith(".facebook.com")


def _is_wall_path(path: str | None) -> bool:
    path = (path or "").lower()
    return any(path == pre or path.startswith(pre + "/") for pre in _WALL_PREFIXES)


def login_wall_target(url: str) -> str | None:
    """The page a Facebook login wall was guarding, or None.

    https://www.facebook.com/login/?next=<urlencoded target>&... -> <target>
    Only facebook.com targets are accepted (never follow an off-site next=),
    and a next= that is itself a wall or the bare homepage is rejected.
    """
    try:
        p = urlparse(url or "")
        if not is_facebook_host(p.hostname) or not _is_wall_path(p.path):
            return None
        nxt = (parse_qs(p.query).get("next") or [None])[0]
        if not nxt:
            return None
        t = urlparse(nxt)
        if t.scheme not in ("http", "https") or not is_facebook_host(t.hostname):
            return None
        if _is_wall_path(t.path) or (t.path or "/").strip("/") == "":
            return None
        return nxt
    except Exception:
        return None


def facebook_photo_ref(url: str) -> dict | None:
    """{'fbid': ..., 'set': ... or None} when `url` is a Facebook photo, else None.

    Accepts a login wall wrapping a photo URL (?next=) as the photo itself.
    """
    try:
        url = login_wall_target(url) or url
        p = urlparse(url or "")
        if not is_facebook_host(p.hostname):
            return None
        path = p.path or ""
        qs = parse_qs(p.query)
        set_token = (qs.get("set") or [None])[0]
        if _PHOTO_PHP_RE.match(path):
            fbid = (qs.get("fbid") or [None])[0]
            if fbid and fbid.isdigit():
                return {"fbid": fbid, "set": set_token}
            return None
        m = _PAGE_PHOTOS_RE.match(path)
        if m:
            mid = m.group("mid") or ""
            if not set_token and _SET_TOKEN_RE.match(mid):
                set_token = mid
            return {"fbid": m.group("fbid"), "set": set_token}
    except Exception:
        pass
    return None


def canonical_facebook_photo_url(url: str) -> str | None:
    """One stable URL per photo (cache key + what gets fetched), or None."""
    ref = facebook_photo_ref(url)
    if not ref:
        return None
    q = {"fbid": ref["fbid"]}
    if ref.get("set"):
        q["set"] = ref["set"]
    return "https://www.facebook.com/photo.php?" + urlencode(q)


def _reel_id_from_story_url(p) -> str | None:
    """Reel id when a /share/r/ link was redirected to story.php.

    /share/r/<code>/ -> /story.php?story_fbid=<reel id>&id=<page>&share_url=<the /share/r/ link>
    The numeric story_fbid IS the reel id (the post's own permalink is
    /reel/<story_fbid>/), and /reel/<id>/ is the shape yt-dlp extracts best.
    Only applied when share_url proves the link was a reel share.
    """
    try:
        if not re.match(r"^/story\.php/?$", p.path or "", re.I):
            return None
        qs = parse_qs(p.query)
        fbid = (qs.get("story_fbid") or [""])[0]
        share = urlparse((qs.get("share_url") or [""])[0])
        if fbid.isdigit() and is_facebook_host(share.hostname) and \
                re.match(r"^/share/r/", share.path or "", re.I):
            return fbid
    except Exception:
        pass
    return None


# Post permalinks: the URL names a POST, which may hold a video, photos or only
# text. yt-dlp's Facebook extractor accepts these and, when the post has no
# video, fails with "No video formats found!".
_POST_PERMALINK_RES = (
    re.compile(r"^/(?:story|permalink)\.php/?$", re.I),          # ?story_fbid=<post>&id=<page>
    re.compile(r"^/[^/]+/posts/[^/]+/?$", re.I),                 # /<page>/posts/<id or pfbid>
    re.compile(r"^/groups/[^/]+/(?:permalink|posts)/[^/]+/?$", re.I),
)


def is_facebook_post_permalink(url: str) -> bool:
    """True for story.php / permalink.php / <page>/posts/<id> / group post URLs."""
    try:
        p = urlparse(url or "")
        if not is_facebook_host(p.hostname):
            return False
        path = p.path or ""
        if _POST_PERMALINK_RES[0].match(path):
            fbid = (parse_qs(p.query).get("story_fbid") or [""])[0]
            return bool(fbid)
        return any(rx.match(path) for rx in _POST_PERMALINK_RES[1:])
    except Exception:
        return False


# yt-dlp errors that mean "this Facebook URL has no video to download" (as
# opposed to a timeout, a too-long video, ffmpeg trouble ...).
_NO_VIDEO_ERROR_MARKERS = ("unsupported url", "no video formats found")


def download_error_means_no_video(error: str | None) -> bool:
    s = (error or "").lower()
    return any(m in s for m in _NO_VIDEO_ERROR_MARKERS)


_UNSUPPORTED_URL_RE = re.compile(r"Unsupported URL:\s*(https?://[^\s'\"<>\x1b]+)", re.I)


def target_from_unsupported_url_error(error: str) -> str | None:
    """Canonical URL of the post named inside a yt-dlp wall error, or None.

    yt-dlp's generic extractor follows a share link to Facebook's login wall
    and reports  "ERROR: Unsupported URL: https://www.facebook.com/login/?next=<post>".
    The post it could not reach is right there in ?next=. When there is no
    wall, the error names the post itself (photo.php / story.php).
    """
    m = _UNSUPPORTED_URL_RE.search(error or "")
    if not m:
        return None
    named = m.group(1).rstrip(".,;)")
    target = login_wall_target(named)
    if not target and (facebook_photo_ref(named) or is_facebook_post_permalink(named)):
        # No wall this time: yt-dlp followed the share link all the way to the
        # post and reports THAT as unsupported, e.g.
        #   "Unsupported URL: https://www.facebook.com/photo.php?fbid=..&set=a...&share_url=.."
        # (a photo — nothing for yt-dlp to download, but the photo path reads it).
        target = named
    if not target or re.match(r"^/share(?:/|$)", urlparse(target).path or "", re.I):
        return None
    return canonical_facebook_url(target)


def canonical_facebook_url(url: str) -> str:
    """Canonical www.facebook.com URL that KEEPS the params identifying the
    object. Several Facebook objects live entirely in the query string
    (photo.php?fbid=, story.php?story_fbid=&id=, permalink.php?...); dropping the
    query turns them into a URL that points at nothing.
    """
    photo = canonical_facebook_photo_url(url)
    if photo:
        return photo
    p = urlparse(url)
    reel = _reel_id_from_story_url(p)
    if reel:
        return f"https://www.facebook.com/reel/{reel}/"
    kept = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=False)
            if k in _FB_IDENTITY_PARAMS]
    out = f"https://www.facebook.com{p.path}"
    return out + ("?" + urlencode(kept) if kept else "")


# ── parsing ──────────────────────────────────────────────────────────────────

_JSON_STR = r'"((?:[^"\\]|\\.)*)"'
_MESSAGE_TEXT_RE = re.compile(r'"message":\{(?:(?!"message":\{).){0,1500}?"text":' + _JSON_STR, re.S)
_IMAGE_URI_RE = re.compile(r'"image":\{"uri":' + _JSON_STR)
_HIRES_IMAGE_RE = re.compile(r'"(?:viewer_image|photo_image)":\{[^{}]{0,200}?"uri":' + _JSON_STR)


def _json_str(raw: str) -> str:
    try:
        return json.loads('"' + raw + '"')
    except Exception:
        return raw.replace("\\/", "/")


def _is_content_image(uri: str) -> bool:
    """A post photo on Facebook's CDN (not a profile picture, emoji or static asset)."""
    try:
        p = urlparse(uri)
    except Exception:
        return False
    host = (p.hostname or "").lower()
    if p.scheme != "https" or not host.endswith("fbcdn.net") or host.startswith("static."):
        return False
    # t39.30808-1 / t1.30497-1 etc. ("-1" suffix) are profile pictures.
    if re.search(r"/t\d+\.\d+-1/", p.path):
        return False
    # Thumbnail renditions (stp=..._s160x160...) are avatars/previews, not the photo.
    return not re.search(r"stp=[^&]*_s\d{2,3}x\d{2,3}(?:_|&|$)", p.query or "")


def parse_photo_page(html: str, fbid: str | None = None) -> dict | None:
    """Caption + image from a facebook.com photo page (photo.php / /photos/...).

    The page ships its data as JSON inside <script type="application/json">:
      "__isNode":"Photo","id":"<fbid>", ... "image":{"uri":"https:\\/\\/scontent..."}
      "message":{ ...ranges..., "text":"<full caption>"}
    Returns {'caption', 'image_urls', 'author', 'canonical', 'caption_truncated'} or None when the
    page carries neither (a wall, a removed post).
    """
    if not html:
        return None

    # Caption: the longest message text on the page is the post body (comments
    # are not server-rendered into this blob for logged-out views).
    caption = ""
    for m in _MESSAGE_TEXT_RE.finditer(html):
        t = _json_str(m.group(1)).strip()
        if len(t) > len(caption):
            caption = t

    # Image: prefer the one attached to this photo's own node.
    image = None
    if fbid:
        for anchor in re.finditer(r'"id":"%s"' % re.escape(fbid), html):
            window = html[anchor.end(): anchor.end() + 6000]
            m = _HIRES_IMAGE_RE.search(window) or _IMAGE_URI_RE.search(window)
            if m and _is_content_image(_json_str(m.group(1))):
                image = _json_str(m.group(1))
                break
    if not image:
        for rx in (_HIRES_IMAGE_RE, _IMAGE_URI_RE):
            for m in rx.finditer(html):
                u = _json_str(m.group(1))
                if _is_content_image(u):
                    image = u
                    break
            if image:
                break

    author, canonical = "", ""
    caption_truncated = False
    head = html[:400000]
    try:
        soup = BeautifulSoup(head, "html.parser")
        if not image:
            og = soup.find("meta", attrs={"property": "og:image"})
            if og and _is_content_image(og.get("content") or ""):
                image = og.get("content")
        if not caption:
            for attrs in ({"property": "og:description"}, {"name": "description"}):
                tag = soup.find("meta", attrs=attrs)
                if tag and (tag.get("content") or "").strip():
                    caption = tag.get("content").strip()
                    # Meta descriptions are cut at ~150 chars ("...").
                    caption_truncated = True
                    break
        link = soup.find("link", attrs={"rel": "canonical"})
        canonical = (link.get("href") or "") if link else ""
        title = soup.find("meta", attrs={"property": "og:title"})
        author = ((title.get("content") or "") if title else "").split("|")[0].strip()
    except Exception:
        pass
    if not author and canonical:
        m = re.match(r"^/([^/]+)/photos/", urlparse(canonical).path or "")
        author = m.group(1) if m else ""

    if not image and not caption:
        return None
    return {
        "caption": caption,
        "image_urls": [image] if image else [],
        "author": author,
        "canonical": canonical,
        "caption_truncated": caption_truncated,
    }


def parse_embed_page(html: str) -> dict | None:
    """Caption + image(s) from Facebook's public embed (/plugins/post.php).

    Markup: <div data-testid="post_message" class="userContent"> holds the FULL
    caption; the part behind "See more" is in <span class="text_exposed_show">
    and the visible "..." in <span class="text_exposed_hide">. Photos are
    <a href=".../photo.php?fbid=..."><img src="https://scontent..."></a>.
    """
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None

    caption = ""
    msg = soup.select_one('[data-testid="post_message"]') or soup.select_one(".userContent")
    if msg is not None:
        for hide in msg.select(".text_exposed_hide"):
            hide.decompose()
        for br in msg.find_all("br"):
            br.replace_with("\n")
        parts = []
        blocks = msg.find_all("p") or [msg]
        for b in blocks:
            text = b.get_text()
            text = "\n".join(line.strip() for line in text.split("\n"))
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                parts.append(text)
        caption = "\n\n".join(parts)

    images: list[str] = []

    def _add(src):
        if src and _is_content_image(src) and src not in images:
            images.append(src)

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "photo" not in href:
            continue
        for img in a.find_all("img"):
            _add(img.get("src") or img.get("data-src"))
    if not images:  # single-photo layouts without a photo link
        for img in soup.select("img.scaledImageFitWidth, img.scaledImageFitHeight"):
            _add(img.get("src") or img.get("data-src"))

    author = ""
    for a in soup.find_all("a", href=True):
        m = re.match(r"^(?:https://www\.facebook\.com)?/([^/?#]+)/posts/", a["href"])
        if m:
            author = m.group(1)
            break

    if not caption and not images:
        return None
    return {"caption": caption, "image_urls": images, "author": author, "canonical": "",
            "caption_truncated": False}


# ── fetching ─────────────────────────────────────────────────────────────────

def embed_url_for(url: str) -> str:
    return ("https://www.facebook.com/plugins/post.php?href="
            + quote(url, safe="") + "&show_text=true&width=500")


_CREDS_RE = re.compile(r"//[^/@\s]+@")


def _err_text(e: Exception) -> str:
    """Exception type + the END of its message (requests puts the actual cause —
    "407 Proxy Authentication Required", "timed out" — last), credentials removed."""
    msg = _CREDS_RE.sub("//***@", str(e))
    return f"{type(e).__name__}: {'…' + msg[-220:] if len(msg) > 220 else msg}"


def _describe_unparsed(html: str) -> str:
    """Why a 200 page gave us nothing — for the log line."""
    m = re.search(r"<title[^>]*>(.*?)</title>", html[:200000], re.S | re.I)
    title = re.sub(r"\s+", " ", m.group(1)).strip()[:80] if m else ""
    low = html.lower()
    flags = [name for name, hit in (
        ("login-form", 'id="login_form"' in low or 'name="login"' in low or "/login/device-based" in low),
        ("no-message-json", '"message":{' not in html),
        ("no-fbcdn-image", "fbcdn.net" not in low),
        ("no-post_message", "post_message" not in low and "usercontent" not in low),
    ) if hit]
    return f"{len(html)} bytes, title={title!r}, {'/'.join(flags) or 'content markers present'}"


def _dump(dump_dir, kind: str, url: str, html: str, log) -> None:
    if not dump_dir or not html:
        return
    try:
        import hashlib
        import os
        os.makedirs(dump_dir, exist_ok=True)
        path = os.path.join(
            dump_dir, f"fb_{kind}_{hashlib.sha256(url.encode()).hexdigest()[:12]}.html")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(html)
        log(f"[fb-photo] dumped unparsed {kind} HTML to {path}")
    except Exception as e:  # noqa: BLE001 — diagnostics must never break the request
        log(f"[fb-photo] dump failed: {type(e).__name__}")


def _get(session, url, *, proxies, timeout, log, dead_routes=None):
    route = "proxy" if proxies else "direct"
    try:
        # Short CONNECT timeout: a dead proxy must not eat the whole budget.
        resp = session.get(url, headers=_NAV_HEADERS, allow_redirects=True,
                           timeout=(min(5.0, timeout), timeout), proxies=proxies)
    except requests.exceptions.RequestException as e:
        log(f"[fb-photo] {route} fetch failed: {_err_text(e)}")
        # Could not even connect (proxy down / bad credentials / no route):
        # the next request over the same route would fail the same way.
        if dead_routes is not None and isinstance(e, (
                requests.exceptions.ConnectionError, requests.exceptions.ConnectTimeout)):
            dead_routes.add(route)
        return None
    final = urlparse(resp.url or url)
    if _is_wall_path(final.path):
        log(f"[fb-photo] {'proxy' if proxies else 'direct'} fetch hit a wall ({final.path})")
        return None
    if resp.status_code != 200:
        log(f"[fb-photo] {'proxy' if proxies else 'direct'} fetch HTTP {resp.status_code}")
        return None
    return resp.text


def fetch_facebook_photo_post(
    url: str,
    *,
    session_factories=None,
    proxy: str | None = None,
    proxy_first: bool = False,
    timeout: float = 10.0,
    budget_sec: float = 18.0,
    log=print,
    dump_dir: str | None = None,
) -> dict | None:
    """Caption + image URLs for a Facebook photo/post URL, or None.

    session_factories: callables returning a requests.Session, tried in order
      for the photo PAGE (e.g. cookie-less first, then the logged-in jar). The
      embed plugin is always fetched cookie-less — it is public by design.
    proxy: optional fallback proxy URL (direct is tried first unless proxy_first).
      A route that fails to CONNECT is not tried again within this call.
    dump_dir: when set, HTML that was fetched (HTTP 200) but could not be
      parsed is written there for inspection.

    Result: {'caption', 'image_urls', 'author', 'canonical', 'source', 'url'}
    where source is 'page', 'embed' or 'page+embed'.
    """
    t0 = time.time()
    session_factories = list(session_factories or [requests.Session])
    ref = facebook_photo_ref(url)
    target = canonical_facebook_photo_url(url) or url
    proxy_cfg = {"http": proxy, "https": proxy} if proxy else None
    routes = [None] + ([proxy_cfg] if proxy_cfg else [])
    if proxy_first:
        routes.reverse()

    def _left() -> float:
        return budget_sec - (time.time() - t0)

    dead_routes: set[str] = set()

    def _route(proxies) -> str:
        return "proxy" if proxies else "direct"

    page = None
    if ref:  # only photo URLs have a page we know how to parse
        for proxies in routes:
            for make in session_factories:
                if _left() <= 1 or _route(proxies) in dead_routes:
                    break
                html = _get(make(), target, proxies=proxies, timeout=min(timeout, _left()),
                            log=log, dead_routes=dead_routes)
                page = parse_photo_page(html, ref["fbid"]) if html else None
                if html and not page:
                    log(f"[fb-photo] {_route(proxies)} photo page fetched but unreadable: "
                        f"{_describe_unparsed(html)}")
                    _dump(dump_dir, "page", target, html, log)
                if page and page["image_urls"]:
                    break
                page = page if (page and page["caption"]) else None
            if page and page["image_urls"]:
                break

    # The embed is needed when the page was walled, and for multi-photo posts
    # (set=pcb.<post>): the page shows one photo, the embed shows the set.
    multi = bool(ref and (ref.get("set") or "").lower().startswith("pcb."))
    embed = None
    if (not page or not page["image_urls"] or not page["caption"]
            or page.get("caption_truncated") or multi):
        for proxies in routes:
            if _left() <= 1:
                break
            if _route(proxies) in dead_routes:
                continue
            html = _get(requests.Session(), embed_url_for(target), proxies=proxies,
                        timeout=min(timeout, _left()), log=log, dead_routes=dead_routes)
            embed = parse_embed_page(html) if html else None
            if html and not embed:
                log(f"[fb-photo] {_route(proxies)} embed fetched but unreadable: "
                    f"{_describe_unparsed(html)}")
                _dump(dump_dir, "embed", target, html, log)
            if embed:
                break

    if not page and not embed:
        return None
    if page and embed:
        out = dict(page)
        if len(embed["caption"]) > len(page["caption"]):
            out["caption"] = embed["caption"]
            out["caption_truncated"] = False
        if len(embed["image_urls"]) > len(page["image_urls"]):
            out["image_urls"] = embed["image_urls"]
        out["author"] = page["author"] or embed["author"]
        out["source"] = "page+embed"
    else:
        out = dict(page or embed)
        out["source"] = "page" if page else "embed"
    out["url"] = target
    log(f"[fb-photo] {out['source']}: {len(out['image_urls'])} image(s), "
        f"caption {len(out['caption'])} chars in {time.time() - t0:.2f}s")
    return out
