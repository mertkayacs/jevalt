"""Shared pytest fixtures."""

import pytest

from jevalt import cli


@pytest.fixture(autouse=True)
def all_extras_installed(monkeypatch):
    """Pretend optional extras are installed: CI runs without llama_cpp, torch or transformers."""
    monkeypatch.setattr(cli, "_installed", lambda module: True)
