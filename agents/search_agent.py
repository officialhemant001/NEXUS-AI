"""
JARVIS AI — Web Search Agent
==============================
Real web search using DuckDuckGo (no API key required).

Capabilities:
- Text search → structured results
- News search
- Result summarisation for LLM consumption
- Safe URL extraction
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

MAX_RESULTS = 10
SNIPPET_MAX_LEN = 300  # Max chars per snippet in output


class SearchAgent:
    """
    Agent for web searching via DuckDuckGo's unofficial API.

    No API key needed. Results are formatted for LLM consumption
    so DeepSeek can synthesise a natural response.
    """

    def __init__(self) -> None:
        logger.info("SearchAgent initialised (engine: DuckDuckGo).")

    async def search(self, query: str, num_results: int = 5) -> str:
        """
        Perform a web search and return formatted results.

        Args:
            query: The search query.
            num_results: Number of results to return (max 10).

        Returns:
            Formatted string of search results.
        """
        if not query.strip():
            return "No search query provided."

        num_results = min(num_results, MAX_RESULTS)
        logger.info("Searching: '%s' (n=%d)", query, num_results)

        try:
            results = await self._ddg_search(query, num_results)
            if not results:
                return f"No results found for: {query}"
            return self._format_results(query, results)
        except Exception as e:
            logger.error("Search failed for '%s': %s", query, e)
            return f"Search error: {str(e)}. Try rephrasing your query."

    async def search_news(self, query: str, num_results: int = 5) -> str:
        """Search for news articles."""
        try:
            results = await self._ddg_news(query, num_results)
            if not results:
                return f"No news found for: {query}"
            return self._format_news_results(query, results)
        except Exception as e:
            logger.error("News search failed: %s", e)
            return f"News search error: {str(e)}"

    async def get_quick_answer(self, query: str) -> str | None:
        """
        Get a quick instant answer from DuckDuckGo (for math, conversions, etc.)
        Returns None if no instant answer available.
        """
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, self._fetch_instant_answer, query)
            return result
        except Exception:
            return None

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    async def _ddg_search(self, query: str, max_results: int) -> list[dict]:
        """Async wrapper around DuckDuckGo text search."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._sync_ddg_search, query, max_results
        )

    def _sync_ddg_search(self, query: str, max_results: int) -> list[dict]:
        """Synchronous DuckDuckGo search (run in executor)."""
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(
                    ddgs.text(
                        query,
                        max_results=max_results,
                        safesearch="moderate",
                    )
                )
            return results
        except Exception as e:
            logger.error("DDG sync search error: %s", e)
            return []

    async def _ddg_news(self, query: str, max_results: int) -> list[dict]:
        """Async DuckDuckGo news search."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._sync_ddg_news, query, max_results
        )

    def _sync_ddg_news(self, query: str, max_results: int) -> list[dict]:
        """Synchronous DuckDuckGo news search."""
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                return list(ddgs.news(query, max_results=max_results))
        except Exception as e:
            logger.error("DDG news error: %s", e)
            return []

    def _fetch_instant_answer(self, query: str) -> str | None:
        """Fetch DuckDuckGo instant answer (Abstract)."""
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                answers = list(ddgs.answers(query))
                if answers:
                    return answers[0].get("text", "")
        except Exception:
            pass
        return None

    @staticmethod
    def _format_results(query: str, results: list[dict]) -> str:
        """Format search results for LLM consumption."""
        lines = [f"Web search results for: '{query}'", "─" * 60]
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("href", r.get("url", ""))
            body = r.get("body", r.get("snippet", ""))[:SNIPPET_MAX_LEN]
            lines.append(f"\n[{i}] {title}")
            lines.append(f"    URL: {url}")
            if body:
                lines.append(f"    {body}")
        return "\n".join(lines)

    @staticmethod
    def _format_news_results(query: str, results: list[dict]) -> str:
        """Format news results for LLM consumption."""
        lines = [f"News results for: '{query}'", "─" * 60]
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("url", "")
            source = r.get("source", "")
            date = r.get("date", "")
            body = r.get("body", "")[:SNIPPET_MAX_LEN]
            lines.append(f"\n[{i}] {title}")
            lines.append(f"    Source: {source} | Date: {date}")
            lines.append(f"    URL: {url}")
            if body:
                lines.append(f"    {body}")
        return "\n".join(lines)
