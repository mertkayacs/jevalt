"""`jevalt ask` reads and checks the request before it loads the model."""

import io
import json

import pytest

from jevalt import cli

REQUEST = {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}}


class FakeEngine:
    def __init__(self):
        self.requests = []

    def predict(self, request):
        self.requests.append(request)
        return {"model": "fake", "answers": {}}


@pytest.fixture
def engine(monkeypatch):
    """A mocked `load_engine`; `loads` counts how often the model would have been loaded."""
    fake = FakeEngine()
    fake.loads = 0

    def load_engine(args):
        fake.loads += 1
        return fake

    monkeypatch.setattr(cli, "load_engine", load_engine)
    return fake


def fails(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    err = capsys.readouterr().err
    assert stop.value.code == 2
    assert err.startswith("jevalt: ") and len(err.splitlines()) == 1 and "Traceback" not in err
    return err


def test_missing_path_stops_before_the_model_loads(engine, capsys, tmp_path):
    missing = tmp_path / "reqest.json"

    err = fails(["ask", str(missing)], capsys)

    assert "request file not found" in err and str(missing) in err
    assert engine.loads == 0


@pytest.mark.parametrize("text", ['{"state": "x",', "", "not json"])
def test_invalid_json_in_a_file_stops_before_the_model_loads(engine, capsys, tmp_path, text):
    path = tmp_path / "request.json"
    path.write_text(text)

    err = fails(["ask", str(path)], capsys)

    assert "invalid JSON" in err and str(path) in err
    assert engine.loads == 0


def test_invalid_inline_json_stops_before_the_model_loads(engine, capsys):
    err = fails(["ask", '{"state": '], capsys)

    assert "invalid JSON in the request argument" in err
    assert engine.loads == 0


def test_invalid_json_on_stdin_stops_before_the_model_loads(engine, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("{oops"))

    err = fails(["ask", "-"], capsys)

    assert "invalid JSON in stdin" in err
    assert engine.loads == 0


def test_a_request_that_is_not_an_object_stops_before_the_model_loads(engine, capsys):
    err = fails(["ask", "[1, 2]"], capsys)

    assert "must be a JSON object" in err and "list" in err
    assert engine.loads == 0


def test_a_directory_is_reported_in_one_line(engine, capsys, tmp_path):
    err = fails(["ask", str(tmp_path)], capsys)

    assert "cannot read request file" in err
    assert engine.loads == 0


def test_valid_json_from_a_file(engine, capsys, tmp_path):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(REQUEST))

    cli.main(["ask", str(path)])

    assert engine.requests == [REQUEST] and engine.loads == 1
    assert json.loads(capsys.readouterr().out) == {"model": "fake", "answers": {}}


def test_valid_json_from_stdin(engine, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(REQUEST)))

    cli.main(["ask", "-"])

    assert engine.requests == [REQUEST] and engine.loads == 1


def test_valid_inline_json(engine, capsys):
    cli.main(["ask", json.dumps(REQUEST)])

    assert engine.requests == [REQUEST] and engine.loads == 1


def test_compact_prints_one_json_line(engine, capsys):
    cli.main(["ask", "--compact", json.dumps(REQUEST)])

    out = capsys.readouterr().out
    assert out == '{"model":"fake","answers":{}}\n'


def test_compact_keeps_non_ascii_unescaped(engine, capsys, monkeypatch):
    monkeypatch.setattr(engine, "predict", lambda request: {"echo": "ünïcode"})

    cli.main(["ask", "--compact", json.dumps(REQUEST)])

    assert capsys.readouterr().out == '{"echo":"ünïcode"}\n'


def test_default_output_stays_indented(engine, capsys):
    cli.main(["ask", json.dumps(REQUEST)])

    expected = json.dumps({"model": "fake", "answers": {}}, ensure_ascii=False, indent=2) + "\n"
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("extra", [[], ["--compact"]])
def test_rejected_single_request_reports_one_line(engine, capsys, monkeypatch, extra):
    def reject(request):
        raise ValueError("unknown reasoning_mode: 'fast'")

    monkeypatch.setattr(engine, "predict", reject)

    with pytest.raises(SystemExit) as stop:
        cli.main(["ask", *extra, json.dumps(REQUEST)])

    captured = capsys.readouterr()
    assert stop.value.code == 2
    assert captured.err == "jevalt: invalid request: unknown reasoning_mode: 'fast'\n"
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_missing_state_stops_before_the_model_loads(engine, capsys):
    payload = {"questions": {"q": {"type": "noul", "instructions": "?"}}}

    err = fails(["ask", json.dumps(payload)], capsys)

    assert "`state`" in err
    assert engine.loads == 0


def test_empty_string_state_is_accepted(engine, capsys):
    payload = {"state": "", "questions": {"q": {"type": "noul", "instructions": "?"}}}

    cli.main(["ask", json.dumps(payload)])

    assert engine.requests == [payload] and engine.loads == 1
    assert json.loads(capsys.readouterr().out) == {"model": "fake", "answers": {}}


@pytest.mark.parametrize(
    "payload",
    [
        {"state": "x"},
        {"state": "x", "questions": {}},
        {"state": "x", "questions": []},
    ],
)
def test_missing_or_empty_questions_stops_before_the_model_loads(engine, capsys, payload):
    err = fails(["ask", json.dumps(payload)], capsys)

    assert "`state`" in err and "non-empty `questions` object" in err
    assert engine.loads == 0
