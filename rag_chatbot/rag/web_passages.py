"""Extract scoreable passages from public HTML search results."""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import httpx


def public_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
        return False
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    return bool(addresses) and all(ipaddress.ip_address(addr[4][0]).is_global for addr in addresses)


def extract_passages(html: bytes) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("nav, header, footer, aside, script, style, noscript, [hidden]"):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    passages = []
    for block in body.select("p, tr"):
        if block.name == "p" and block.find_parent("tr"):
            continue
        if block.name == "tr":
            cells = block.find_all(["td", "th"], recursive=False)
            if not block.find("td"):
                continue
            table = block.find_parent("table")
            header = table.find("tr") if table else None
            labels = header.find_all("th", recursive=False) if header else []
            values = [cell.get_text(" ", strip=True) for cell in cells]
            if labels and len(labels) == len(values):
                values = [
                    f"{label.get_text(' ', strip=True)}: {value}"
                    for label, value in zip(labels, values)
                ]
            text = " | ".join(values)
        else:
            text = block.get_text(" ", strip=True)
        words = text.split()
        # Keep each candidate small enough for the evaluator's 512-token input.
        for start in range(0, len(words), 180):
            passages.append(" ".join(words[start : start + 180]))
            if len(passages) == 80:
                return passages
    return passages


async def fetch_passages(client, url):
    """Check redirects individually and isolate failures to one page."""
    try:
        async with asyncio.timeout(18):
            for _ in range(4):
                if not await asyncio.to_thread(public_url, url):
                    return []
                async with client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["location"])
                        continue
                    response.raise_for_status()
                    if "html" not in response.headers.get("content-type", "").lower():
                        return []
                    data = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        data.extend(chunk)
                        if len(data) > 3_000_000:
                            return []
                    return await asyncio.to_thread(extract_passages, bytes(data))
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, KeyError):
        return []
    return []


async def fetch_pages(urls):
    async with httpx.AsyncClient(timeout=8, headers={"User-Agent": "DocumentCRAG/1.0"}) as client:
        return await asyncio.gather(*(fetch_passages(client, url) for url in urls[:5]))
