import asyncio
import json

import pytest

import httpx
from mcp.server.mcpserver.exceptions import UnexpectedToolError
from mcp_types import CallToolResult

import govscape.mcp_server as mcp_server
from govscape.mcp_server import create_server


def _mock_client(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    """Make httpx.AsyncClient() (as used inside govscape.mcp_server) route all
    requests through handler instead of the network."""
    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(mcp_server.httpx, "AsyncClient", client_factory)


def _search_response(results: list[dict]) -> dict:
    return {
        "results": results,
        "pagination": {
            "page": 1,
            "page_size": 3,
            "has_next_page": False,
            "total_count": len(results),
            "total_pages": 1,
        },
    }


def _raw_result() -> dict:
    return {
        "pdf": "abc123",
        "page": "3",
        "distance": 0.1234,
        "jpeg": "/img/abc123_3.jpeg",
        "image": {"pack": "pack0", "start": 0, "end": 99},
        "crawl_url": "https://epa.gov/doc.pdf",
        "crawl_date": "2024-01-01",
        "sub_domain": "epa.gov",
        "has_more_crawls": False,
        "crawl_instances": [
            {
                "crawl_url": "https://epa.gov/doc.pdf",
                "crawl_date": "2024-01-01",
                "sub_domain": "epa.gov",
            }
        ],
    }


def test_search_pages_sends_query_and_filters_to_the_search_api(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_search_response([]))

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    asyncio.run(
        server.call_tool(
            "search_pages",
            {
                "query": "wildfire smoke",
                "search_type": "hybrid",
                "domain": "epa.gov",
                "crawl_after": "2023-01-01",
                "crawl_before": "2023-12-31",
                "page": 2,
            },
        )
    )

    assert captured["url"] == "http://example.test/api/search/"
    assert captured["body"] == {
        "query": "wildfire smoke",
        "search_type": "hybrid",
        "filters": {
            "sub_domain": "epa.gov",
            "crawled_after": "2023-01-01",
            "crawled_before": "2023-12-31",
        },
        "page": 2,
    }


def test_search_pages_defaults_to_textual_search_with_no_filters(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_search_response([]))

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    asyncio.run(server.call_tool("search_pages", {"query": "wildfire smoke"}))

    assert captured["body"] == {
        "query": "wildfire smoke",
        "search_type": "textual",
        "filters": {},
        "page": 1,
    }


def test_search_pages_reshapes_results_for_the_assistant(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_search_response([_raw_result()]))

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    result = asyncio.run(server.call_tool("search_pages", {"query": "wildfire smoke"}))

    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert result.structured_content == {
        "results": [
            {
                "pdf": "abc123",
                "page": "3",
                "crawl_url": "https://epa.gov/doc.pdf",
                "crawl_date": "2024-01-01",
                "sub_domain": "epa.gov",
                "has_more_crawls": False,
                "crawl_instances": [
                    {
                        "crawl_url": "https://epa.gov/doc.pdf",
                        "crawl_date": "2024-01-01",
                        "sub_domain": "epa.gov",
                    }
                ],
            }
        ],
        "pagination": {
            "page": 1,
            "page_size": 3,
            "has_next_page": False,
            "total_count": 1,
            "total_pages": 1,
        },
    }


def test_search_pages_raises_on_search_api_errors(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"status": "error", "message": "boom"})

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    with pytest.raises(UnexpectedToolError):
        asyncio.run(server.call_tool("search_pages", {"query": "wildfire smoke"}))


def test_get_pdf_requests_the_pages_endpoint_with_an_encoded_pdf_id(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "images": [],
                "page_image_ranges": [],
                "crawl_url": "",
                "crawl_date": "",
                "sub_domain": "",
                "has_more_crawls": False,
                "crawl_instances": [],
            },
        )

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    asyncio.run(server.call_tool("get_pdf", {"pdf": "some/digest"}))

    assert captured["url"] == "http://example.test/api/pages/some%2Fdigest"


def test_get_pdf_reshapes_the_response_for_the_assistant(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "images": ["/img/abc123_0.jpeg", "/img/abc123_1.jpeg"],
                "page_image_ranges": [],
                "crawl_url": "https://epa.gov/doc.pdf",
                "crawl_date": "2024-01-01",
                "sub_domain": "epa.gov",
                "has_more_crawls": False,
                "crawl_instances": [
                    {
                        "crawl_url": "https://epa.gov/doc.pdf",
                        "crawl_date": "2024-01-01",
                        "sub_domain": "epa.gov",
                    }
                ],
            },
        )

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    result = asyncio.run(server.call_tool("get_pdf", {"pdf": "abc123"}))

    assert isinstance(result, CallToolResult)
    assert result.is_error is False
    assert result.structured_content == {
        "pdf": "abc123",
        "page_count": 2,
        "crawl_url": "https://epa.gov/doc.pdf",
        "crawl_date": "2024-01-01",
        "sub_domain": "epa.gov",
        "has_more_crawls": False,
        "crawl_instances": [
            {
                "crawl_url": "https://epa.gov/doc.pdf",
                "crawl_date": "2024-01-01",
                "sub_domain": "epa.gov",
            }
        ],
    }


def test_get_pdf_raises_on_pages_api_errors(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"status": "error", "message": "boom"})

    _mock_client(monkeypatch, handler)
    server = create_server("http://example.test/api")

    with pytest.raises(UnexpectedToolError):
        asyncio.run(server.call_tool("get_pdf", {"pdf": "abc123"}))
