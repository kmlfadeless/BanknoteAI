"""The test suite itself cannot reach the internet or see real credentials (tests/conftest.py)."""

import os

import pytest
import requests

from tests.conftest import OutboundNetworkBlocked


def test_outbound_connections_are_blocked():
    with pytest.raises((OutboundNetworkBlocked, requests.exceptions.ConnectionError)):
        requests.get("https://api.numista.com/v3/types", timeout=2)


def test_no_real_credentials_and_no_dotenv():
    assert os.environ["BANKNOTEAI_NO_DOTENV"] == "1"
    assert not os.environ.get("NUMISTA_API_KEY") and not os.environ.get("OPENROUTER_API_KEY")
    assert os.environ["LANGSMITH_TRACING"] == "false"
