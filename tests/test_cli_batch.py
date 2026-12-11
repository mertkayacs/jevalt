"""`jevalt ask --jsonl` answers one request per line with a single model load."""

import io
import json

import pytest

from jevalt import cli

ONE = {"state": "first", "questions": {"q": {"type": "noul", "instructions": "?"}}}
TWO = {"state": "second, with ünïcode", "questions": {"q": {"type": "noul", "instructions": "?"}}}
THREE = {"state": "third", "questions": {"q": {"type": "noul", "instructions": "?"}}}


class FakeEngine:
    def __init__(self):
        self.requests = []

    def predict(self, request):
        if request.get("reasoning") == "sideways":
            raise ValueError("reasoning must be one of ['auto', 'off', 'on']")
        self.requests.append(request)
        return {"model": "fake", "echo": request["state"], "answers": {"q": {"type": "noul", "noul": 0.5}}}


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


def jsonl(*requests) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)


def fails(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    captured = capsys.readouterr()
    assert stop.value.code == 2
    assert captured.err.startswith("jevalt: ") and len(captured.err.splitlines()) == 1 and "Traceback" not in captured.err
    return captured


def test_a_file_is_answered_line_by_line_in_order_with_one_load(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(jsonl(ONE, TWO, THREE), encoding="utf-8")

    cli.main(["ask", "--jsonl", str(path)])

    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line)["echo"] for line in lines] == ["first", "second, with ünïcode", "third"]
    assert engine.requests == [ONE, TWO, THREE]
    assert engine.loads == 1


def test_each_response_is_one_compact_line(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(jsonl(TWO), encoding="utf-8")

    cli.main(["ask", "--jsonl", str(path)])

    out = capsys.readouterr().out
    assert out == '{"model":"fake","echo":"second, with ünïcode","answers":{"q":{"type":"noul","noul":0.5}}}\n'


def test_stdin_is_read_with_a_dash(engine, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(jsonl(ONE, TWO)))

    cli.main(["ask", "--jsonl", "-"])

    assert [json.loads(line)["echo"] for line in capsys.readouterr().out.splitlines()] == ["first", "second, with ünïcode"]
    assert engine.loads == 1


def test_empty_lines_are_skipped_and_a_last_line_needs_no_newline(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text("\n" + json.dumps(ONE) + "\n\n   \n" + json.dumps(THREE), encoding="utf-8")

    cli.main(["ask", "--jsonl", str(path)])

    assert [json.loads(line)["echo"] for line in capsys.readouterr().out.splitlines()] == ["first", "third"]


def test_an_empty_file_prints_nothing(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text("", encoding="utf-8")

    cli.main(["ask", "--jsonl", str(path)])

    assert capsys.readouterr().out == ""


def test_a_malformed_line_is_named_by_its_number_counting_empty_lines(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps(ONE) + "\n\n{not json}\n" + json.dumps(THREE) + "\n", encoding="utf-8")

    captured = fails(["ask", "--jsonl", str(path)], capsys)

    assert captured.err.startswith("jevalt: line 3: invalid JSON: ")
    # the line before it was already answered, the one after it was not
    assert [json.loads(line)["echo"] for line in captured.out.splitlines()] == ["first"]
    assert engine.requests == [ONE]


@pytest.mark.parametrize("line, got", [("[1, 2]", "list"), ('"text"', "str"), ("7", "int"), ("null", "NoneType")])
def test_a_line_that_is_not_an_object_is_named_by_its_number(engine, capsys, tmp_path, line, got):
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps(ONE) + "\n" + line + "\n", encoding="utf-8")

    captured = fails(["ask", "--jsonl", str(path)], capsys)

    assert captured.err == f"jevalt: line 2: the request must be a JSON object, got {got}\n"


def test_a_request_the_engine_refuses_is_named_by_its_number(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(jsonl(ONE, {**TWO, "reasoning": "sideways"}, THREE), encoding="utf-8")

    captured = fails(["ask", "--jsonl", str(path)], capsys)

    assert captured.err == "jevalt: line 2: invalid request: reasoning must be one of ['auto', 'off', 'on']\n"
    assert engine.requests == [ONE]


def test_a_missing_file_stops_before_the_model_loads(engine, capsys, tmp_path):
    missing = tmp_path / "nope.jsonl"

    captured = fails(["ask", "--jsonl", str(missing)], capsys)

    assert captured.err.startswith(f"jevalt: cannot read JSON Lines file {missing}: ")
    assert engine.loads == 0


def test_a_file_that_is_not_utf8_stops_with_one_line(engine, capsys, tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_bytes(json.dumps(ONE).encode() + b"\n" + b'{"state": "\xff\xfe"}\n')

    captured = fails(["ask", "--jsonl", str(path)], capsys)

    assert captured.err.startswith("jevalt: the JSON Lines input is not UTF-8: ")


@pytest.mark.parametrize("argv", [["ask"], ["ask", "{}", "--jsonl", "requests.jsonl"]])
def test_one_request_or_a_batch_not_both_and_not_neither(engine, capsys, argv):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)

    assert stop.value.code == 2
    assert "ask takes one request, or --jsonl FILE for many" in capsys.readouterr().err
    assert engine.loads == 0


def test_the_single_request_path_is_unchanged(engine, capsys):
    cli.main(["ask", json.dumps(ONE)])

    out = capsys.readouterr().out
    assert out == json.dumps({"model": "fake", "echo": "first", "answers": {"q": {"type": "noul", "noul": 0.5}}}, ensure_ascii=False, indent=2) + "\n"
    assert engine.loads == 1
