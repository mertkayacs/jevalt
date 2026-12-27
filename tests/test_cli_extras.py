"""Missing optional extras stop with one line and code 2 before the model loads."""

import json
from types import SimpleNamespace

import pytest

from jevalt import cli

_REAL_INSTALLED = cli._installed
REQUEST = json.dumps({"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}})


@pytest.fixture
def engine(monkeypatch):
    """Mocked `load_engine` recording each call."""
    calls = []
    monkeypatch.setattr(cli, "load_engine", lambda a: calls.append(a) or SimpleNamespace(predict=lambda r: {}))
    return calls


def fails(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    err = capsys.readouterr().err
    assert stop.value.code == 2
    assert err.startswith("jevalt: ") and len(err.splitlines()) == 1 and "Traceback" not in err
    return err


def test_missing_gguf_dependency(engine, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "_installed", lambda m: m not in {"llama_cpp", "huggingface_hub"})
    err = fails(["ask", "--file", str(tmp_path / "missing.gguf"), REQUEST], capsys)
    assert "llama_cpp" in err and "huggingface_hub" in err and "jevalt[gguf]" in err and not engine


def test_missing_hf_dependency(engine, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_installed", lambda m: m != "torch")
    err = fails(["ask", "--backend", "hf", REQUEST], capsys)
    assert "torch" in err and "jevalt[hf]" in err and not engine


def test_missing_uvicorn_stops_before_loading(engine, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_installed", lambda m: m != "uvicorn")
    err = fails(["serve"], capsys)
    assert "uvicorn" in err and "jevalt[serve]" in err and not engine


def test_serve_and_gguf_missing_share_one_bracket(engine, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_installed", lambda m: m not in {"uvicorn", "llama_cpp"})
    err = fails(["serve"], capsys)
    assert "uvicorn" in err and "llama_cpp" in err and "jevalt[serve,gguf]" in err and not engine


def test_local_file_needs_no_huggingface_hub(engine, monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"")
    monkeypatch.setattr(cli, "_installed", lambda m: m != "huggingface_hub")
    cli.main(["ask", "--file", str(model), REQUEST])
    assert len(engine) == 1


def test_installed_checks_real_modules():
    assert _REAL_INSTALLED("json") is True
    assert _REAL_INSTALLED("jevalt_no_such_module_xyz") is False
