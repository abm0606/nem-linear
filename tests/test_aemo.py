"""Download code is tested WITHOUT the internet by replacing requests.get with a fake
("mocking"). This is how you test code that talks to an API."""

import pandas as pd
import pytest
import requests

from nemprice.data import aemo

TEMPLATE = "https://example.com/PRICE_AND_DEMAND_{yyyymm}_{region}.csv"
FAKE_CSV = b'REGION,SETTLEMENTDATE,TOTALDEMAND,RRP,PERIODTYPE\nNSW1,2021/10/01 00:05:00,7000,50.1,TRADE\n'


class FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code
        self.text = content.decode()

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.HTTPError(f"status {self.status_code}")


def test_month_range_rolls_over_year():
    assert aemo.month_range("2021-11", "2022-02") == [(2021, 11), (2021, 12), (2022, 1), (2022, 2)]


def test_month_range_single_month():
    assert aemo.month_range("2022-06", "2022-06") == [(2022, 6)]


def test_month_range_full_sample_length():
    assert len(aemo.month_range("2021-10", "2026-09")) == 60


def test_build_url_zero_pads_month():
    assert aemo.build_url("NSW1", 2021, 3, TEMPLATE) == \
        "https://example.com/PRICE_AND_DEMAND_202103_NSW1.csv"


def test_raw_filename():
    assert aemo.raw_filename("SA1", 2022, 7) == "PRICE_AND_DEMAND_202207_SA1.csv"


def test_download_month_saves_file_and_sends_user_agent(tmp_path, monkeypatch):
    calls = {}

    def fake_get(url, headers=None, timeout=None, **kwargs):
        calls["url"], calls["headers"], calls["timeout"] = url, headers, timeout
        return FakeResponse(FAKE_CSV)

    monkeypatch.setattr(requests, "get", fake_get)
    path = aemo.download_month("NSW1", 2021, 10, tmp_path, TEMPLATE, user_agent="test-agent")
    assert path.exists()
    assert path.read_bytes() == FAKE_CSV
    assert calls["url"].endswith("PRICE_AND_DEMAND_202110_NSW1.csv")
    assert calls["headers"]["User-Agent"] == "test-agent"
    assert calls["timeout"] is not None, "always set a timeout, or a dead server hangs forever"


def test_download_month_skips_existing_file(tmp_path, monkeypatch):
    existing = tmp_path / aemo.raw_filename("NSW1", 2021, 10)
    existing.write_bytes(FAKE_CSV)

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("downloaded a file that already exists")

    monkeypatch.setattr(requests, "get", must_not_be_called)
    assert aemo.download_month("NSW1", 2021, 10, tmp_path, TEMPLATE, user_agent="x") == existing


def test_download_month_raises_on_http_error(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(b"Forbidden", 403))
    with pytest.raises(requests.HTTPError):
        aemo.download_month("NSW1", 2021, 10, tmp_path, TEMPLATE, user_agent="x")
    assert not (tmp_path / aemo.raw_filename("NSW1", 2021, 10)).exists(), \
        "don't leave an error page on disk pretending to be data"


def test_load_raw_stacks_files_and_filters_regions(tmp_path):
    for region in ("NSW1", "SA1"):
        (tmp_path / aemo.raw_filename(region, 2021, 10)).write_text(
            FAKE_CSV.decode().replace("NSW1,", f"{region},"))
    both = aemo.load_raw(tmp_path)
    assert len(both) == 2
    assert set(both["REGION"]) == {"NSW1", "SA1"}
    only_sa = aemo.load_raw(tmp_path, regions=["SA1"])
    assert list(only_sa["REGION"]) == ["SA1"]
    assert isinstance(only_sa, pd.DataFrame)
