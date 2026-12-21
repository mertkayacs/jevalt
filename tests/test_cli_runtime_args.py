"""Runtime options reach the engine and invalid values stop before a model loads."""

import argparse
import sys
import types

import pytest

from jevalt import cli
from jevalt.engine import DecisionEngine
from jevalt.format import Compiled

REQUEST = '{"state": "Refund asked 41 days after purchase.", "questions": {"refund": {"type": "noul", "instructions": "Allowed?"}}, "reasoning": "on"}'


class StubBackend:
    name = "stub"

    def __init__(self):
        self.max_tokens_seen = []

    def field_logits(self, text: str, compiled: Compiled):
        return [[1.0] + [0.0] * (len(f.symbols) - 1) for f in compiled.fields]

    def continue_reasoning(self, prefix: str, max_tokens: int) -> str:
        self.max_tokens_seen.append(max_tokens)
        return "The purchase is too old."

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.fixture
def stub(monkeypatch):
    """`load_engine` with the model loading replaced: it builds the engine the way the CLI does,
    on a stub backend, and records how often it was asked to."""
    backend = StubBackend()
    loads = []
    real = cli.load_engine

    def fake_backend(*args, **kwargs):
        backend.options = kwargs
        return backend

    def load_engine(args):
        loads.append(args)
        return real(args)

    module = types.ModuleType("jevalt.backends.llamacpp")
    module.LlamaCppBackend = fake_backend
    monkeypatch.setitem(sys.modules, "jevalt.backends.llamacpp", module)
    monkeypatch.setattr(cli, "load_engine", load_engine)
    backend.loads = loads
    return backend


@pytest.fixture
def local_gguf(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    return str(path)


@pytest.mark.parametrize("command", ["ask", "serve"])
@pytest.mark.parametrize("flags, batch, layers", [
    ([], 512, 0),
    (["--batch-size", "1", "--gpu-layers", "0"], 1, 0),
    (["--batch-size", "128", "--gpu-layers", "8"], 128, 8),
])
def test_gguf_options(stub, local_gguf, monkeypatch, command, flags, batch, layers):
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "jevalt.server", types.SimpleNamespace(create_app=lambda engine: engine))
    argv = [command, "--file", local_gguf, *flags]
    if command == "ask":
        argv.append(REQUEST)
    cli.main(argv)
    assert stub.options["n_batch"] == batch
    assert stub.options["n_gpu_layers"] == layers


@pytest.mark.parametrize("command", ["ask", "serve"])
@pytest.mark.parametrize("flag, value", [
    ("--batch-size", "0"), ("--batch-size", "-1"), ("--batch-size", "1.5"),
    ("--gpu-layers", "-1"), ("--gpu-layers", "many"),
])
def test_invalid_gguf_options_stop_before_load(stub, local_gguf, capsys, command, flag, value):
    argv = [command, "--file", local_gguf, flag, value]
    if command == "ask":
        argv.append(REQUEST)
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    assert stub.loads == []
    assert f"argument {flag}: expected" in capsys.readouterr().err


def test_the_default_is_256(stub, local_gguf, capsys):
    cli.main(["ask", "--file", local_gguf, REQUEST])
    assert stub.max_tokens_seen == [256]


@pytest.mark.parametrize("value", ["1", "64", "1024"])
def test_ask_passes_the_value_to_continue_reasoning(stub, local_gguf, capsys, value):
    cli.main(["ask", "--file", local_gguf, "--max-reasoning-tokens", value, REQUEST])
    assert stub.max_tokens_seen == [int(value)]


def test_serve_builds_its_engine_with_the_value(stub, local_gguf, monkeypatch):
    served = {}
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **kwargs: served.update(kwargs)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    server = types.ModuleType("jevalt.server")
    server.create_app = lambda engine: served.setdefault("engine", engine)
    monkeypatch.setitem(sys.modules, "jevalt.server", server)

    cli.main(["serve", "--file", local_gguf, "--max-reasoning-tokens", "48"])

    assert served["engine"].max_reasoning_tokens == 48
    assert isinstance(served["engine"], DecisionEngine)


@pytest.mark.parametrize("command", ["ask", "serve"])
@pytest.mark.parametrize("value", ["0", "-1", "-256", "1.5", "many", ""])
def test_a_value_that_is_not_a_positive_whole_number_stops_before_the_model_loads(stub, local_gguf, capsys, command, value):
    argv = [command, "--file", local_gguf, f"--max-reasoning-tokens={value}"]
    if command == "ask":
        argv.append(REQUEST)
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    assert stub.loads == []
    err = capsys.readouterr().err
    assert "argument --max-reasoning-tokens: expected a positive whole number" in err


def test_a_namespace_without_the_flag_keeps_the_default(stub, local_gguf):
    args = argparse.Namespace(backend="gguf", model=None, file=local_gguf, calibration=None, ctx=8192, threads=None, device=None, mmap=False, no_repack=False)
    assert cli.load_engine(args).max_reasoning_tokens == 256


@pytest.mark.parametrize("value", ["0", "65536", "70000", "-1", "abc", ""])
def test_a_port_out_of_range_stops_before_the_model_loads(stub, local_gguf, capsys, monkeypatch, value):
    served = {}
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **kwargs: served.update(kwargs)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["serve", "--file", local_gguf, f"--port={value}"])
    assert stopped.value.code == 2
    assert stub.loads == []
    assert served == {}
    err = capsys.readouterr().err
    assert "argument --port: expected a port from 1 to 65535" in err


@pytest.mark.parametrize("value, expected", [("1", 1), ("8000", 8000), ("65535", 65535)])
def test_serve_passes_a_valid_port_to_uvicorn(stub, local_gguf, monkeypatch, value, expected):
    served = {}
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **kwargs: served.update(kwargs)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    server = types.ModuleType("jevalt.server")
    server.create_app = lambda engine: engine
    monkeypatch.setitem(sys.modules, "jevalt.server", server)

    cli.main(["serve", "--file", local_gguf, "--port", value])

    assert served["port"] == expected
