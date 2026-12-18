"""The default test suite is offline: a real socket connection is a test failure."""

import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail if a test opens a network connection."""
    def blocked(*args, **kwargs):
        raise AssertionError("a test attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
