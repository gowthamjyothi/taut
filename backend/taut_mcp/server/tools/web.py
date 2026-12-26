"""Real-time web search and webpage reader tools for the TAUT MCP server."""

import ipaddress
import os
import re
from html import unescape
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from mcp.server.fastmcp import FastMCP

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
MAX_RESULTS_LIMIT = 10
MAX_READ_CHARS = 12_000
MAX_SNIPPET_CHARS = 600

_http_timeout = httpx.Timeout(20.0, connect=10.0)
_USER_AGENT = "TAUT-Agent/1.0 (+https://taut.twss.shop)"


def _is_safe_public_url(url: str) -> bool:
    """Allow only public http/https URLs and block localhost/private IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(
        ".local"
    ):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        )
    except ValueError:
        return True


def _clean_html_text(html: str) -> str:
    """Strip scripts/styles/tags and collapse whitespace into readable text."""
    stripped = re.sub(
        r"<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>",
        " ",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    stripped = re.sub(r"<[^>]+>", " ", stripped)
    return re.sub(r"\s+", " ", unescape(stripped)).strip()


def _extract_title(html: str) -> str:
    match = re.search(
        r"<title[^>]*>(.*?)</title>", html, flags=re.DOTALL | re.IGNORECASE
    )
    if not match:
        return ""
    return re.sub(r"\s+", " ", unescape(match.group(1))).strip()


async def _search_tavily(
    query: str, max_results: int, api_key: str
) -> list[dict[str, str]]:
    async with httpx.AsyncClient(timeout=_http_timeout) as client:
        response = await client.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": max_results,
            },
        )
        response.raise_for_status()
        payload = response.json()

    results: list[dict[str, str]] = []
    for item in payload.get("results", []):
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title", ""))[:200],
                "url": str(item.get("url", "")),
                "snippet": str(item.get("content", ""))[:MAX_SNIPPET_CHARS],
            }
        )
    return results


async def _search_duckduckgo_fallback(
    query: str, max_results: int
) -> list[dict[str, str]]:
    async with httpx.AsyncClient(
        timeout=_http_timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        response = await client.post(DDG_LITE_URL, data={"q": query})
        response.raise_for_status()
        html = response.text

    links = re.findall(
        r'<a[^>]+class=["\']result-link["\'][^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    snippets = re.findall(
        r'<td[^>]+class=["\']result-snippet["\'][^>]*>(.*?)</td>',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )

    results: list[dict[str, str]] = []
    for idx, (raw_href, raw_title) in enumerate(links[:max_results]):
        href = unescape(raw_href)
        if "uddg=" in href:
            parsed = parse_qs(urlparse(href).query)
            href = unquote(parsed.get("uddg", [href])[0])
        snippet_raw = snippets[idx] if idx < len(snippets) else ""
        results.append(
            {
                "title": _clean_html_text(raw_title)[:200],
                "url": href,
                "snippet": _clean_html_text(snippet_raw)[:MAX_SNIPPET_CHARS],
            }
        )
    return results


async def search_web(query: str, max_results: int = 5) -> dict[str, object]:
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    limit = min(max(int(max_results), 1), MAX_RESULTS_LIMIT)

    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if tavily_key:
        results = await _search_tavily(cleaned_query, limit, tavily_key)
        provider = "tavily"
    else:
        results = await _search_duckduckgo_fallback(cleaned_query, limit)
        provider = "duckduckgo"

    return {
        "query": cleaned_query,
        "provider": provider,
        "count": len(results),
        "results": results,
    }


async def read_webpage(url: str, max_chars: int = 8000) -> dict[str, object]:
    cleaned_url = (url or "").strip()
    if not _is_safe_public_url(cleaned_url):
        raise ValueError("URL must be a valid public http:// or https:// address")

    char_limit = min(max(int(max_chars), 500), MAX_READ_CHARS)
    async with httpx.AsyncClient(
        timeout=_http_timeout,
        follow_redirects=True,
        max_redirects=5,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        response = await client.get(cleaned_url)
        response.raise_for_status()
        final_url = str(response.url)
        if not _is_safe_public_url(final_url):
            raise ValueError("Redirected URL is not a public address")
        html = response.text

    title = _extract_title(html)
    text = _clean_html_text(html)
    truncated = len(text) > char_limit
    return {
        "url": final_url,
        "title": title,
        "truncated": truncated,
        "content": text[:char_limit],
    }


# --- Topic image search (the chat tab's image side worker) --------------
# A separate image-first web search: real images about a topic, plus the
# pages they came from. Tavily answers when a key is configured (its
# search returns images with descriptions); otherwise Wikipedia's public
# API does — no key needed, and every image carries its article page.

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_PAGE_URL = "https://en.wikipedia.org/wiki/"
MAX_IMAGE_ALT_CHARS = 160


def _image_entry(url, alt, source_url, source_name):
    """One validated image entry, or None when any URL is not a public
    http(s) address (blocks javascript:/private-network images)."""
    url = str(url or "").strip()
    source_url = str(source_url or "").strip()
    if not _is_safe_public_url(url) or not _is_safe_public_url(source_url):
        return None
    return {
        "url": url,
        "alt": str(alt or "").strip()[:MAX_IMAGE_ALT_CHARS],
        "source_url": source_url,
        "source_name": str(source_name or "").strip()[:120],
    }


async def _topic_images_tavily(query: str, max_results: int, api_key: str):
    """Tavily image search: the payload's images are the picture results
    and its results are the reference pages for the topic."""
    async with httpx.AsyncClient(timeout=_http_timeout) as client:
        response = await client.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "include_image_descriptions": True,
                "max_results": max_results,
            },
        )
        response.raise_for_status()
        payload = response.json()

    images = []
    for item in payload.get("images") or []:
        if isinstance(item, dict):
            url, alt = item.get("url"), item.get("description")
        else:
            url, alt = str(item), ""
        host = urlparse(str(url or "")).hostname or ""
        entry = _image_entry(url, alt or query, url, host)
        if entry:
            images.append(entry)
        if len(images) == max_results:
            break

    sites = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "")
        if not _is_safe_public_url(url):
            continue
        sites.append({"title": str(item.get("title") or "")[:200], "url": url})
    return images, sites


async def _topic_images_wikipedia(query: str, max_results: int):
    """Wikipedia image search: one generator call returns the top pages
    with their lead image and a one-sentence extract, so every image
    carries the article it illustrates."""
    # A couple of extra pages beyond the image budget: some articles
    # have no lead thumbnail, and those pages should not consume the
    # panel's image slots.
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": str(min(max_results + 2, MAX_RESULTS_LIMIT)),
        "prop": "pageimages|extracts",
        "exintro": "1",
        "explaintext": "1",
        "exsentences": "1",
        "piprop": "thumbnail",
        "pithumbsize": "640",
        "format": "json",
    }
    async with httpx.AsyncClient(
        timeout=_http_timeout, headers={"User-Agent": _USER_AGENT}
    ) as client:
        response = await client.get(WIKIPEDIA_API_URL, params=params)
        response.raise_for_status()
        payload = response.json()

    pages = (payload.get("query") or {}).get("pages") or {}
    images, sites = [], []
    for page in pages.values():
        if not isinstance(page, dict):
            continue
        title = str(page.get("title") or "").strip()
        if not title:
            continue
        article_url = WIKIPEDIA_PAGE_URL + quote(
            title.replace(" ", "_"), safe="!()'*.-_~"
        )
        sites.append({"title": title, "url": article_url})
        thumbnail = ((page.get("thumbnail") or {}).get("source")) or ""
        extract = str(page.get("extract") or "").strip()
        entry = _image_entry(
            thumbnail, extract or title, article_url, f"Wikipedia · {title}"
        )
        if entry:
            images.append(entry)
    return images, sites


async def search_topic_images(query: str, max_results: int = 3) -> dict[str, object]:
    """Image-first web search for a topic, for the chat's image panel.

    Returns {"provider", "images", "sites"} where each image is
    {url, alt, source_url, source_name} and each site {title, url}.
    Tavily answers when a key is configured; Wikipedia is the keyless
    fallback (and the fallback when Tavily finds nothing).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    limit = min(max(int(max_results), 1), MAX_RESULTS_LIMIT)

    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if tavily_key:
        try:
            images, sites = await _topic_images_tavily(
                cleaned_query, limit, tavily_key
            )
            if images:
                return {"provider": "tavily", "images": images, "sites": sites}
        except Exception:
            pass  # fall through to the keyless provider

    images, sites = await _topic_images_wikipedia(cleaned_query, limit)
    return {"provider": "wikipedia", "images": images, "sites": sites}


def register_web_tools(mcp: FastMCP) -> None:
    """Register real-time web search and webpage reading tools onto FastMCP."""

    @mcp.tool()
    async def web_search(query: str, max_results: int = 5) -> dict[str, object]:
        """Search the live web for current facts, news, documentation, or prices."""
        return await search_web(query, max_results=max_results)

    @mcp.tool()
    async def web_read(url: str, max_chars: int = 8000) -> dict[str, object]:
        """Fetch a public webpage URL and extract its readable text content."""
        return await read_webpage(url, max_chars=max_chars)
