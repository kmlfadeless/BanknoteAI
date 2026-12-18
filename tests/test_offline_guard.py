"""The test suite itself cannot reach the internet or see real credentials (tests/conftest.py)."""

import os

import pytest
import socket

from tests.conftest import OutboundNetworkBlocked


def test_outbound_connections_are_blocked():
    with socket.socket() as connection, pytest.raises(OutboundNetworkBlocked):
        connection.connect(("192.0.2.1", 443))  # Reserved documentation address, no DNS lookup.


def test_no_real_credentials_and_no_dotenv():
    assert os.environ["BANKNOTEAI_NO_DOTENV"] == "1"
    assert not os.environ.get("NUMISTA_API_KEY") and not os.environ.get("OPENROUTER_API_KEY")
    assert os.environ["LANGSMITH_TRACING"] == "false"
