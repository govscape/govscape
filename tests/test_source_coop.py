import logging

import pytest

from botocore.credentials import Credentials

from scripts.data_prep import source_coop
from scripts.data_prep.source_coop import check_egress, make_session, resolve_target

PRODUCT = "govscape/eota-tabular-archive"


def _metadata(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    """Fake the EC2 instance metadata service, e.g. placement/region."""
    fake = {
        key.replace("__", "/").replace("_", "-"): value for key, value in values.items()
    }
    monkeypatch.setattr(source_coop, "_instance_metadata", fake.get)


def test_direct_route_writes_into_the_regional_bucket() -> None:
    target = resolve_target("direct", PRODUCT)
    assert target.bucket == "us-west-2.opendata.source.coop"
    assert target.prefix == "govscape/eota-tabular-archive/"
    assert target.endpoint_url == "https://s3.us-west-2.amazonaws.com"
    assert target.region == "us-west-2"


def test_proxy_route_uses_the_account_as_bucket() -> None:
    target = resolve_target("proxy", f"/{PRODUCT}/")
    assert (target.bucket, target.prefix) == ("govscape", "eota-tabular-archive/")
    assert target.endpoint_url == "https://data.source.coop"


@pytest.mark.parametrize("product", ["", "govscape", "govscape/", "a/b/c"])
def test_product_must_be_account_and_product(product: str) -> None:
    with pytest.raises(ValueError, match="account"):
        resolve_target("direct", product)


def test_direct_route_from_the_bucket_region_is_allowed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _metadata(monkeypatch, placement__region="us-west-2", public_ipv4="1.2.3.4")
    check_egress(resolve_target("direct", PRODUCT), allow_egress=False)
    assert not caplog.records


@pytest.mark.parametrize("region", ["us-east-2", None])
def test_direct_route_from_elsewhere_is_refused(
    monkeypatch: pytest.MonkeyPatch, region: str | None
) -> None:
    _metadata(monkeypatch, **({"placement__region": region} if region else {}))
    with pytest.raises(ValueError, match="--allow_egress"):
        check_egress(resolve_target("direct", PRODUCT), allow_egress=False)


def test_proxy_route_is_refused_without_allow_egress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _metadata(monkeypatch, placement__region="us-west-2", public_ipv4="1.2.3.4")
    with pytest.raises(ValueError, match="egress"):
        check_egress(resolve_target("proxy", PRODUCT), allow_egress=False)


def test_allow_egress_continues_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _metadata(monkeypatch, placement__region="us-east-2")
    with caplog.at_level(logging.WARNING):
        check_egress(resolve_target("direct", PRODUCT), allow_egress=True)
    assert "us-east-2" in caplog.text


def test_missing_public_ip_warns_about_nat(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _metadata(monkeypatch, placement__region="us-west-2")
    with caplog.at_level(logging.WARNING):
        check_egress(resolve_target("direct", PRODUCT), allow_egress=False)
    assert "NAT gateway" in caplog.text


def test_prompted_credentials_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["KEY", "SECRET", ""])
    monkeypatch.setattr(source_coop.getpass, "getpass", lambda _prompt: next(answers))
    credentials = make_session(None, False, prompt=True).get_credentials()
    assert (credentials.access_key, credentials.secret_key) == ("KEY", "SECRET")
    assert credentials.token is None


def test_default_credential_chain_is_never_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="--profile"):
        make_session(None, False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    with pytest.raises(ValueError, match="AWS_ACCESS_KEY_ID"):
        make_session(None, True)


def test_instance_credentials_come_only_from_the_instance_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The test environment sets AWS_* variables, which must not be picked up.
    monkeypatch.setattr(
        source_coop.InstanceMetadataProvider,
        "load",
        lambda _self: Credentials("ROLE-KEY", "ROLE-SECRET", "ROLE-TOKEN"),
    )
    credentials = make_session(None, False, instance_credentials=True)
    assert credentials.get_credentials().access_key == "ROLE-KEY"


def test_instance_credentials_need_an_instance_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(source_coop.InstanceMetadataProvider, "load", lambda _: None)
    with pytest.raises(ValueError, match="instance role"):
        make_session(None, False, instance_credentials=True)
