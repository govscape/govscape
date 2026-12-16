# This file defines a minimal MCP server that exposes GovScape's search API as
# tools for AI assistants (search_pages, get_pdf). It is a thin client: it
# calls the existing HTTP API (see govscape/api/endpoints/search.py and
# govscape/api/endpoints/pages.py) and reshapes the results for an assistant.
# It does not touch the search pipeline or indexes directly.
import os
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from pydantic import Field

# Matches interface/src/lib/utils/fetch.js's dev default.
DEFAULT_API_BASE_URL = os.environ.get("GOVSCAPE_API_URL", "http://localhost:8080/api")


def _build_filters(
    domain: str | None, crawl_after: str | None, crawl_before: str | None
) -> dict[str, str]:
    filters = {}
    if domain:
        filters["sub_domain"] = domain
    if crawl_after:
        filters["crawled_after"] = crawl_after
    if crawl_before:
        filters["crawled_before"] = crawl_before
    return filters


def _reshape_result(result: dict[str, Any]) -> dict[str, Any]:
    """Drop UI-only fields (JPEG paths, packed image byte ranges, raw distance
    scores) that aren't actionable for an assistant."""
    return {
        "pdf": result.get("pdf"),
        "page": result.get("page"),
        "crawl_url": result.get("crawl_url"),
        "crawl_date": result.get("crawl_date"),
        "sub_domain": result.get("sub_domain"),
        "has_more_crawls": result.get("has_more_crawls", False),
        "crawl_instances": result.get("crawl_instances", []),
    }


async def _search_pages(
    api_base_url: str,
    query: str,
    search_type: str,
    domain: str | None,
    crawl_after: str | None,
    crawl_before: str | None,
    page: int,
) -> dict[str, Any]:
    body = {
        "query": query,
        "search_type": search_type,
        "filters": _build_filters(domain, crawl_after, crawl_before),
        "page": page,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{api_base_url}/search/", json=body)
    response.raise_for_status()
    data = response.json()
    return {
        "results": [_reshape_result(r) for r in data.get("results", [])],
        "pagination": data.get("pagination", {}),
    }


async def _get_pdf(api_base_url: str, pdf: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.get(f"{api_base_url}/pages/{quote(pdf, safe='')}")
    response.raise_for_status()
    data = response.json()
    # "images" (one JPEG per page) and "page_image_ranges" (packed pages) are
    # mutually exclusive; only one is ever populated.
    page_count = len(data.get("images", [])) + len(data.get("page_image_ranges", []))
    return {
        "pdf": pdf,
        "page_count": page_count,
        "crawl_url": data.get("crawl_url", ""),
        "crawl_date": data.get("crawl_date", ""),
        "sub_domain": data.get("sub_domain", ""),
        "has_more_crawls": data.get("has_more_crawls", False),
        "crawl_instances": data.get("crawl_instances", []),
    }


def create_server(api_base_url: str = DEFAULT_API_BASE_URL) -> MCPServer:
    """Build the GovScape MCP server, calling the GovScape API at api_base_url
    (e.g. "http://localhost:8080/api" or "https://govscape.net/api")."""
    server = MCPServer(name="govscape")

    @server.tool(description="Search pages of archived .gov PDFs")
    async def search_pages(
        query: Annotated[str, Field(description="Search query text")],
        search_type: Annotated[
            str,
            Field(
                description=(
                    "One of 'textual', 'visual', 'keyword', 'hybrid', "
                    "'hybrid_visual_keyword', 'hybrid_text_visual', or "
                    "'hybrid_weights'"
                )
            ),
        ] = "textual",
        domain: Annotated[
            str | None,
            Field(description="Restrict results to this sub-domain, e.g. 'epa.gov'"),
        ] = None,
        crawl_after: Annotated[
            str | None,
            Field(description="Pages crawled on/after this date (YYYY-MM-DD)"),
        ] = None,
        crawl_before: Annotated[
            str | None,
            Field(description="Pages crawled on/before this date (YYYY-MM-DD)"),
        ] = None,
        page: Annotated[
            int, Field(description="Page number for pagination (1-indexed)")
        ] = 1,
    ) -> dict[str, Any]:
        return await _search_pages(
            api_base_url, query, search_type, domain, crawl_after, crawl_before, page
        )

    @server.tool(description="Get a PDF's pages, crawl dates, and original URL")
    async def get_pdf(
        pdf: Annotated[
            str, Field(description="The 'pdf' identifier returned by search_pages")
        ],
    ) -> dict[str, Any]:
        return await _get_pdf(api_base_url, pdf)

    return server
