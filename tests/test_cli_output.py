"""`jevalt ask --output` writes the response to a file only after the model answers."""

import builtins
import json
import sys
import time
import types

import pytest

from jevalt import cli
from tests.test_cli_runtime_args import StubBackend

REQUEST = {
    "state": "Refund asked 41 days after purchase.",
    "questions": {
        "action": {
            "type": "choice",
            "instructions": "What should happen?",
            "criteria": {"ünïcode": "Allow", "deny": "Deny"},
        }
    },
}


@pytest.fixture
def stub(monkeypatch):
    """`load_engine` on `StubBackend`, recording every model load attempt."""
    backend = StubBackend()
    loads = []
    real = cli.load_engine

    def load_engine(args):
        loads.append(args)
        return real(args)

    module = types.ModuleType("jevalt.backends.llamacpp")
    module.LlamaCppBackend = lambda *args, **kwargs: backend
    monkeypatch.setitem(sys.modules, "jevalt.backends.llamacpp", module)
    monkeypatch.setattr(cli, "load_engine", load_engine)
    backend.loads = loads
    return backend


@pytest.fixture
def local_gguf(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    return str(path)


@pytest.fixture
def calibration(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text("{}", encoding="utf-8")
    return str(path)


def _fails_with_one_line(argv, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    captured = capsys.readouterr()
    assert stopped.value.code == 2
    assert captured.out == ""
    assert captured.err.startswith("jevalt: ")
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err
    return captured.err


@pytest.mark.parametrize("extra", [[], ["--compact"]])
def test_output_writes_the_same_utf8_text_and_prints_nothing(stub, local_gguf, capsys, monkeypatch, tmp_path, extra):
    monkeypatch.setattr(time, "perf_counter", lambda: 0.0)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(REQUEST, ensure_ascii=False), encoding="utf-8")
    output_path = tmp_path / "response.json"

    cli.main(["ask", "--file", local_gguf, *extra, str(request_path)])
    expected = capsys.readouterr().out

    cli.main(["ask", "--file", local_gguf, *extra, str(request_path), "--output", str(output_path)])
    captured = capsys.readouterr()

    assert captured.out == ""
    assert output_path.read_bytes() == expected.encode("utf-8")
    assert "ünïcode".encode() in output_path.read_bytes()


@pytest.mark.parametrize("content, expected_loads", [
    ("{bad json", 0),
    (json.dumps({"state": "x", "questions": {}}), 0),
    (json.dumps({**REQUEST, "reasoning": "maybe"}), 1),
])
def test_invalid_request_leaves_existing_output_untouched(stub, local_gguf, calibration, capsys, tmp_path, content, expected_loads):
    request_path = tmp_path / "request.json"
    request_path.write_text(content, encoding="utf-8")
    output_path = tmp_path / "response.json"
    output_path.write_bytes(b"previous response\n")

    _fails_with_one_line(
        ["ask", "--file", local_gguf, "--calibration", calibration, str(request_path), "--output", str(output_path)],
        capsys,
    )

    assert len(stub.loads) == expected_loads
    assert output_path.read_bytes() == b"previous response\n"


def test_missing_output_folder_stops_before_the_model_loads(stub, local_gguf, capsys, tmp_path):
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(REQUEST), encoding="utf-8")
    output_path = tmp_path / "missing" / "response.json"

    _fails_with_one_line(["ask", "--file", local_gguf, str(request_path), "--output", str(output_path)], capsys)

    assert stub.loads == []
    assert not output_path.exists()


@pytest.mark.parametrize("path", ["folder", ""])
def test_output_path_that_is_a_folder_stops_before_the_model_loads(stub, local_gguf, capsys, tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()

    _fails_with_one_line(["ask", "--file", local_gguf, json.dumps(REQUEST), "--output", path], capsys)

    assert stub.loads == []


def test_output_with_jsonl_stops_with_a_usage_error(stub, local_gguf, capsys, tmp_path):
    jsonl_path = tmp_path / "requests.jsonl"
    jsonl_path.write_text(json.dumps(REQUEST) + "\n", encoding="utf-8")
    output_path = tmp_path / "response.json"

    with pytest.raises(SystemExit) as stopped:
        cli.main(["ask", "--file", local_gguf, "--jsonl", str(jsonl_path), "--output", str(output_path)])

    err = capsys.readouterr().err
    assert stopped.value.code == 2
    assert stub.loads == []
    assert "--output" in err and "--jsonl" in err
    assert not output_path.exists()


def test_write_failure_after_answer_reports_one_line(stub, local_gguf, calibration, capsys, monkeypatch, tmp_path):
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(REQUEST), encoding="utf-8")
    output_path = tmp_path / "response.json"
    real_open = builtins.open

    def failing_open(path, *args, **kwargs):
        if path == str(output_path):
            raise OSError("disk full")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)

    err = _fails_with_one_line(
        ["ask", "--file", local_gguf, "--calibration", calibration, str(request_path), "--output", str(output_path)],
        capsys,
    )

    assert len(stub.loads) == 1
    assert "disk full" in err
