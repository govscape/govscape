import argparse

from govscape.mcp_server import DEFAULT_API_BASE_URL, create_server


def _get_arg_parser():
    parser = argparse.ArgumentParser(description="Start the GovScape MCP server")
    parser.add_argument(
        "--api-base-url",
        default=DEFAULT_API_BASE_URL,
        help=(
            "Base URL of the GovScape API to call (default: $GOVSCAPE_API_URL or "
            "http://localhost:8080/api)"
        ),
    )
    parser.add_argument(
        "--transport",
        default="streamable-http",
        choices=["stdio", "streamable-http"],
        help="MCP transport to serve over",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to run the server on (streamable-http only)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8081,
        help="Port to run the server on (streamable-http only)",
    )
    return parser


def main():
    args = _get_arg_parser().parse_args()
    server = create_server(args.api_base_url)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(
            transport=args.transport,
            host=args.host,
            port=args.port,
            stateless_http=True,
            json_response=True,
        )


if __name__ == "__main__":
    main()
