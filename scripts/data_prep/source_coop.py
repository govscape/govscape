"""Write access to Source Coop for the tabular archive scripts.

Two routes reach a product's storage:

- direct: S3 itself, in the bucket that holds the product
  (`{region}.opendata.source.coop`, keys under `{account}/{product}/`), with AWS
  credentials that Source Coop has granted write access. From an EC2 instance in
  the bucket's region this costs no data transfer.
- proxy: the Source data proxy (https://data.source.coop), with credentials that
  Source Coop issues. It is reached over the internet, so uploads to it from AWS
  are billed as internet egress.

`check_egress` refuses a route that would be billed for data transfer unless that
is explicitly allowed. Credentials are only ever taken from an explicit source: a
named AWS profile, the AWS_* environment variables, the EC2 instance's role, or a
hidden prompt. boto3's automatic lookup is never used, so a stray profile or
environment variable cannot decide which account writes to the product.
"""

from __future__ import annotations

import argparse
import getpass
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
import botocore.session
import requests
from botocore.config import Config
from botocore.credentials import (
    CredentialResolver,
    InstanceMetadataFetcher,
    InstanceMetadataProvider,
)
from botocore.exceptions import ProfileNotFound

if TYPE_CHECKING:
    from govscape.data_loader import DataLoader

logger = logging.getLogger(__name__)

ROUTES = ("direct", "proxy")
DEFAULT_REGION = "us-west-2"
PROXY_ENDPOINT = "https://data.source.coop"
_IMDS = "http://169.254.169.254/latest"


@dataclass(frozen=True)
class Target:
    """Where a product's objects live on one route: s3://{bucket}/{prefix}..."""

    route: str
    bucket: str
    prefix: str
    endpoint_url: str
    region: str


def resolve_target(
    route: str,
    product: str,
    region: str = DEFAULT_REGION,
    endpoint_url: str | None = None,
) -> Target:
    """The bucket, key prefix and endpoint for a product ("{account}/{product}")."""
    parts = product.strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("--bucket_name must be {account}/{product}")
    account, name = parts
    if route == "direct":
        return Target(
            route,
            bucket=f"{region}.opendata.source.coop",
            prefix=f"{account}/{name}/",
            endpoint_url=endpoint_url or f"https://s3.{region}.amazonaws.com",
            region=region,
        )
    if route == "proxy":
        # The proxy's URLs are {endpoint}/{account}/{product}/...
        return Target(
            route,
            bucket=account,
            prefix=f"{name}/",
            endpoint_url=endpoint_url or PROXY_ENDPOINT,
            region=region,
        )
    raise ValueError(f"Unknown route {route!r}; expected one of {ROUTES}")


def _instance_metadata(path: str) -> str | None:
    """A value from the EC2 instance metadata service (IMDSv2), or None off EC2."""
    try:
        token = requests.put(
            f"{_IMDS}/api/token",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
            timeout=2,
        )
        token.raise_for_status()
        response = requests.get(
            f"{_IMDS}/meta-data/{path}",
            headers={"X-aws-ec2-metadata-token": token.text},
            timeout=2,
        )
    except requests.RequestException:
        return None
    return response.text if response.ok else None


def machine_region() -> str | None:
    """The AWS region of this EC2 instance, or None if it is not on EC2."""
    return _instance_metadata("placement/region")


def check_egress(target: Target, allow_egress: bool) -> None:
    """Refuse a route on which writing to `target` is billed as data transfer."""
    if target.route == "proxy":
        problem = (
            "the Source data proxy is reached over the internet, so uploads to it "
            "are billed as egress. Use --route direct from an EC2 instance in "
            f"{target.region}"
        )
    else:
        region = machine_region()
        if region == target.region:
            if _instance_metadata("public-ipv4") is None:
                logger.warning(
                    "This instance has no public IP. If its subnet reaches S3 or the "
                    "internet through a NAT gateway, every GB through it is billed; "
                    "use a public subnet, or an S3 gateway endpoint for this bucket."
                )
            return
        where = f"in {region}" if region else "not on EC2"
        problem = (
            f"this machine is {where}, and writing to {target.bucket} "
            f"({target.region}) from outside that region is billed as data "
            f"transfer. Run on an EC2 instance in {target.region}"
        )
    if not allow_egress:
        raise ValueError(f"Refusing to continue: {problem}, or pass --allow_egress.")
    logger.warning("Continuing with --allow_egress although %s.", problem)


def make_session(
    profile: str | None,
    credentials_from_env: bool,
    instance_credentials: bool = False,
    prompt: bool = False,
) -> boto3.Session:
    """A boto3 session using only the one credential source that was chosen."""
    if profile:
        try:
            return boto3.Session(profile_name=profile)
        except ProfileNotFound as error:
            raise ValueError(str(error)) from error
    if instance_credentials:
        # Only the instance's role, refreshed by botocore as it expires.
        core = botocore.session.get_session()
        provider = InstanceMetadataProvider(
            iam_role_fetcher=InstanceMetadataFetcher(timeout=2, num_attempts=3)
        )
        core.register_component("credential_provider", CredentialResolver([provider]))
        if core.get_credentials() is None:
            raise ValueError("No EC2 instance role credentials found")
        return boto3.Session(botocore_session=core)
    if credentials_from_env:
        missing = [
            name
            for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
            if name not in os.environ
        ]
        if missing:
            raise ValueError(f"{', '.join(missing)} not set")
        credentials = {
            "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
            "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
        }
        token = os.environ.get("AWS_SESSION_TOKEN")
    elif prompt:
        credentials = {
            "aws_access_key_id": getpass.getpass(
                "Access key ID (input is hidden): "
            ).strip(),
            "aws_secret_access_key": getpass.getpass("Secret access key: ").strip(),
        }
        token = getpass.getpass("Session token (blank if none): ").strip()
    else:
        raise ValueError(
            "Pass --profile, --instance_credentials or --credentials_from_env"
        )
    return boto3.Session(
        **credentials, **({"aws_session_token": token} if token else {})
    )


def target_client(
    target: Target, session: boto3.Session, max_pool_connections: int = 64
):
    """An S3 client for `target`, with settings both routes accept."""
    return session.client(
        "s3",
        endpoint_url=target.endpoint_url,
        # The proxy ignores the region, but requests are still signed with one.
        region_name=target.region if target.route == "direct" else "us-east-1",
        config=Config(
            retries={"max_attempts": 5, "mode": "standard"},
            max_pool_connections=max_pool_connections,
            # The bucket name holds dots, which virtual-hosted HTTPS cannot serve,
            # and the proxy only takes paths.
            s3={"addressing_style": "path"},
            # S3-compatible services often reject the SDK's newer trailing checksums.
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def add_destination_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags choosing where Source Coop objects go and with which credentials."""
    parser.add_argument(
        "--bucket_name",
        help="Source Coop {account}/{product}, e.g. govscape/eota-tabular-archive",
    )
    parser.add_argument(
        "--route",
        choices=ROUTES,
        default="direct",
        help="direct: S3 itself, in the product's bucket (no egress from an EC2 "
        "instance in --region). proxy: the Source data proxy (billed as egress).",
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help="Region of the product's bucket, {region}.opendata.source.coop.",
    )
    parser.add_argument(
        "--endpoint_url",
        default=None,
        help="Override the route's endpoint (default: S3 in --region, or the proxy).",
    )
    parser.add_argument(
        "--allow_egress",
        action="store_true",
        help="Continue on a route where writing is billed as data transfer.",
    )
    parser.add_argument("--upload_workers", type=int, default=32)
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument("--profile", help="AWS profile to write with")
    credentials.add_argument(
        "--instance_credentials",
        action="store_true",
        help="Write with this EC2 instance's role",
    )
    credentials.add_argument(
        "--credentials_from_env",
        action="store_true",
        help="Read AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN",
    )


def build_destination(
    backend: str,
    bucket_name: str | None = None,
    local_base_dir: str | None = None,
    route: str = "direct",
    region: str = DEFAULT_REGION,
    endpoint_url: str | None = None,
    profile: str | None = None,
    credentials_from_env: bool = False,
    instance_credentials: bool = False,
    allow_egress: bool = False,
    max_pool_connections: int = 64,
) -> DataLoader:
    """Where the archive is published: a Source Coop product, or a local directory.

    `bucket_name` is the product, "{account}/{product}".
    """
    # Imported here: importing govscape loads its embedding models (~5 s, ~0.8 GB),
    # which every extract worker process would otherwise pay for.
    from govscape.data_loader import LocalDataLoader, S3DataLoader

    if backend == "local":
        if not local_base_dir:
            raise ValueError("--local_base_dir is required for the local backend")
        return LocalDataLoader(base_dir=local_base_dir)
    target = resolve_target(route, bucket_name or "", region, endpoint_url)
    check_egress(target, allow_egress)
    session = make_session(profile, credentials_from_env, instance_credentials)
    # S3DataLoader splits "bucket/prefix/" at the first "/" and prepends the prefix
    # to every key.
    return S3DataLoader(
        bucket_name=f"{target.bucket}/{target.prefix}",
        config=Config(),
        s3_client=target_client(target, session, max_pool_connections),
    )


def describe_destination(loader: DataLoader) -> str:
    """A stable name for a destination, to tell whether two runs used the same one."""
    from govscape.data_loader import LocalDataLoader, S3DataLoader

    if isinstance(loader, S3DataLoader):
        endpoint = loader.s3.meta.endpoint_url
        return f"{endpoint}/{loader.bucket_name}/{loader.base_prefix}"
    if isinstance(loader, LocalDataLoader):
        return Path(loader.base_dir).resolve().as_uri()
    raise TypeError(f"Unsupported destination: {type(loader).__name__}")


def object_sizes(loader: DataLoader, prefix: str) -> dict[str, int]:
    """{key: size} for every object under `prefix`, keys relative to the loader."""
    from govscape.data_loader import LocalDataLoader, S3DataLoader

    if isinstance(loader, LocalDataLoader):
        base = Path(loader.base_dir)
        return {
            str(path.relative_to(base)): path.stat().st_size
            for path in (base / prefix).rglob("*")
            if path.is_file()
        }
    if not isinstance(loader, S3DataLoader):
        raise TypeError(f"Unsupported destination: {type(loader).__name__}")
    listed = list_sizes(loader.s3, loader.bucket_name, loader.base_prefix + prefix)
    return {key.removeprefix(loader.base_prefix): size for key, size in listed.items()}


def list_sizes(client, bucket: str, prefix: str) -> dict[str, int]:
    """{key: size} for every object under `prefix` in an S3 bucket."""
    sizes: dict[str, int] = {}
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        sizes.update((item["Key"], item["Size"]) for item in page.get("Contents", []))
    return sizes


def main(argv: list[str] | None = None) -> None:
    """Check that writing to a product costs no data transfer, and that the chosen
    credentials can be found, before a long run starts.
    """
    logging.basicConfig(format="%(levelname)s - %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Check the route and credentials for writing to a product."
    )
    add_destination_arguments(parser)
    args = parser.parse_args(argv)
    try:
        target = resolve_target(
            args.route, args.bucket_name or "", args.region, args.endpoint_url
        )
        check_egress(target, args.allow_egress)
        session = make_session(
            args.profile, args.credentials_from_env, args.instance_credentials
        )
        if session.get_credentials() is None:
            raise ValueError(f"No credentials in profile {args.profile}")
    except ValueError as error:
        sys.exit(str(error))
    logger.info(
        "Writing to s3://%s/%s via %s",
        target.bucket,
        target.prefix,
        target.endpoint_url,
    )


if __name__ == "__main__":
    main()
