"""
JARVIS AI — Browser Agent
===========================
Web browser automation and URL management.

Capabilities:
- Open URLs in the default or specified browser
- Search Google, DuckDuckGo, YouTube, etc.
- Open browser applications (Chrome, Firefox, Edge)
"""

from __future__ import annotations

import asyncio
import logging
import urllib.parse
import webbrowser
from typing import Literal

logger = logging.getLogger(__name__)

# Search engine URL templates
SEARCH_ENGINES: dict[str, str] = {
    "google": "https://www.google.com/search?q={}",
    "duckduckgo": "https://duckduckgo.com/?q={}",
    "youtube": "https://www.youtube.com/results?search_query={}",
    "bing": "https://www.bing.com/search?q={}",
    "wikipedia": "https://en.wikipedia.org/wiki/Special:Search?search={}",
    "github": "https://github.com/search?q={}",
    "stackoverflow": "https://stackoverflow.com/search?q={}",
}

# Browser executable hints for subprocess launching
BROWSER_PATHS: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "firefox": "firefox",
    "mozilla": "firefox",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "brave": "brave",
    "opera": "opera",
}


class BrowserAgent:
    """
    Agent for browser automation tasks.

    Uses the system's default browser via webbrowser module for reliability.
    Falls back to subprocess for launching specific browsers.
    """

    def __init__(self) -> None:
        logger.info("BrowserAgent initialised.")

    async def open_url(self, url: str) -> str:
        """
        Open a URL in the default browser.

        Args:
            url: The URL to open (http/https). Adds https:// if missing.

        Returns:
            Confirmation message.
        """
        if not url:
            return "No URL provided."

        # Add protocol if missing
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        logger.info("Opening URL: %s", url)
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: webbrowser.open(url))
            return f"Opened {url} in your browser."
        except Exception as e:
            logger.error("Failed to open URL %s: %s", url, e)
            return f"Failed to open URL: {str(e)}"

    async def search_in_browser(
        self,
        query: str,
        engine: str = "google",
    ) -> str:
        """
        Perform a web search by opening the browser.

        Args:
            query: The search query.
            engine: Search engine to use (google/duckduckgo/youtube/etc.)

        Returns:
            Confirmation message.
        """
        if not query:
            return "No search query provided."

        engine_lower = engine.lower()
        template = SEARCH_ENGINES.get(engine_lower, SEARCH_ENGINES["google"])
        encoded_query = urllib.parse.quote_plus(query)
        url = template.format(encoded_query)

        logger.info("Browser search: engine=%s, query=%s", engine, query)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: webbrowser.open(url))
        return f"Searching for '{query}' on {engine.title()} in your browser."

    async def open_browser(self, browser: str = "default") -> str:
        """
        Open a specific browser application.

        Args:
            browser: Browser name (chrome/firefox/edge/default).

        Returns:
            Confirmation message.
        """
        import subprocess, sys

        browser_lower = browser.lower()
        executable = BROWSER_PATHS.get(browser_lower)

        if not executable or browser_lower == "default":
            # Open default browser with empty URL
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None, lambda: webbrowser.open("about:blank")
            )
            return "Opened default browser."

        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: subprocess.Popen(
                    executable,
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ),
            )
            return f"Opened {browser.title()}."
        except Exception as e:
            logger.error("Failed to open browser %s: %s", browser, e)
            # Fallback to webbrowser module
            await self.open_url("about:blank")
            return f"Opened browser (fallback). Error with {browser}: {str(e)}"

    async def open_youtube(self, query: str | None = None) -> str:
        """Shortcut to open YouTube, optionally searching."""
        if query:
            return await self.search_in_browser(query, engine="youtube")
        return await self.open_url("https://www.youtube.com")

    async def open_gmail(self) -> str:
        """Open Gmail in the browser."""
        return await self.open_url("https://mail.google.com")

    async def open_github(self, query: str | None = None) -> str:
        """Open GitHub, optionally searching."""
        if query:
            return await self.search_in_browser(query, engine="github")
        return await self.open_url("https://github.com")
