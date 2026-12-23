import os
from urllib.parse import urlsplit

import httpx


def search_web(question: str) -> tuple[list[str], str]:
    """Return up to five distinct result URLs, preferring Wikipedia."""
    key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not key:
        return [], "Web search is unavailable. Set SERPAPI_API_KEY in chatBOT/.env."

    try:
        params = {"engine": "google", "q": question, "api_key": key}
        try:
            response = httpx.get("https://serpapi.com/search.json", params=params, timeout=20)
        except httpx.TimeoutException:
            response = httpx.get("https://serpapi.com/search.json", params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException:
        return [], "SerpApi timed out. Try again later."
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status in (401, 403):
            return [], "SerpApi denied access. Check SERPAPI_API_KEY and account permissions."
        if status == 429:
            return [], "SerpApi rate or quota limit reached."
        return [], f"SerpApi returned HTTP {status}."
    except httpx.RequestError as error:
        if "10013" in str(error):
            return [], "Windows blocked network access to SerpApi (10013). Check network permissions."
        return [], "Could not reach SerpApi. Check the network connection."
    except ValueError:
        return [], "SerpApi returned invalid JSON."

    if not isinstance(data, dict) or data.get("error"):
        return [], "The search provider could not complete this search."
    candidates = {}
    for item in data.get("organic_results") or []:
        url = item.get("link") or ""
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").rstrip(".")
        except ValueError:
            continue
        if host and parsed.scheme in {"https", "http"}:
            candidates[url] = host == "wikipedia.org" or host.endswith(".wikipedia.org")
    if not candidates:
        return [], "SerpApi returned no usable result URLs."
    return sorted(candidates, key=candidates.get, reverse=True)[:5], ""


if __name__ == "__main__":
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    print(search_web("Top 5 batsmen in ODI by runs"))
