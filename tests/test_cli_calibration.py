"""`load_engine` picks the calibration that belongs to the model it loads."""

import json
import sys
import types

import pytest
from fastapi.testclient import TestClient

from jevalt import cli

from .test_engine import REQUEST, StubBackend

DEEM = {"temperatures": {"choice:en": 1.7, "default": 1.0}}
KARAR = {"temperatures": {"choice:tr": 0.8, "default": 1.0}}


class FakeBackend:
    def __init__(self, path, **kwargs):
        self.path = path
        self.revision = kwargs.get("revision")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Fake `huggingface_hub` and both backends, recording every download."""
    calls = []
    repos = {
        "eschatialabs/Deem-4B-GGUF": DEEM,
        "eschatialabs/Karar-4B-GGUF": KARAR,
        "eschatialabs/Deem-4B": DEEM,
        "eschatialabs/Karar-4B": KARAR,
    }

    def hf_hub_download(repo, filename, revision=None):
        calls.append((repo, filename, revision))
        target = tmp_path / "hub" / repo.replace("/", "--") / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename == "calibration.json":
            if repo not in repos:
                raise FileNotFoundError(filename)
            target.write_text(json.dumps(repos[repo]))
        else:
            target.write_bytes(b"GGUF")
        return str(target)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    fake_backend = types.ModuleType("jevalt.backends.llamacpp")
    fake_backend.LlamaCppBackend = FakeBackend
    monkeypatch.setitem(sys.modules, "jevalt.backends.llamacpp", fake_backend)
    fake_hf = types.ModuleType("jevalt.backends.hf")
    fake_hf.HFBackend = FakeBackend
    monkeypatch.setitem(sys.modules, "jevalt.backends.hf", fake_hf)
    return calls


@pytest.fixture
def local_gguf(tmp_path):
    path = tmp_path / "Karar-4B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF")
    return str(path)


def engine(*argv):
    parser_args = ["ask", *argv, "{}"]
    captured = {}

    def fake_predict(self, request):
        captured["engine"] = self
        return {}

    from jevalt.engine import DecisionEngine

    original = DecisionEngine.predict
    DecisionEngine.predict = fake_predict
    try:
        cli.main(parser_args)
    finally:
        DecisionEngine.predict = original
    return captured["engine"]


def with_stub_backend(load_engine):
    """`load_engine` with a backend that can answer, for tests that send a request."""

    def load(args):
        loaded = load_engine(args)
        loaded.backend = StubBackend()
        return loaded

    return load


def test_local_file_without_model_runs_uncalibrated_and_says_so(hub, local_gguf, capsys):
    loaded = engine("--file", local_gguf)

    assert loaded.calibration == {}
    assert loaded.backend.path == local_gguf
    assert loaded.model == "Karar-4B-Q4_K_M"
    assert hub == []
    err = capsys.readouterr().err
    assert "uncalibrated" in err and "--calibration" in err and "--model" in err


def test_model_name_option_only_changes_the_reported_name(hub, local_gguf, capsys):
    loaded = engine("--file", local_gguf, "--model-name", "support-router")

    assert loaded.model == "support-router"
    assert loaded.calibration == {}
    assert loaded.backend.path == local_gguf
    assert hub == []
    assert "uncalibrated" in capsys.readouterr().err

    loaded = engine("--model", "eschatialabs/Karar-4B-GGUF", "--model-name", "support-router")

    assert loaded.model == "support-router"
    assert loaded.calibration == KARAR
    assert hub == [
        ("eschatialabs/Karar-4B-GGUF", cli.DEFAULT_FILE, None),
        ("eschatialabs/Karar-4B-GGUF", "calibration.json", None),
    ]


def test_serve_reports_the_model_name_option_everywhere(hub, local_gguf, monkeypatch):
    served = {}
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, **kwargs: served.update(app=app)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setattr(cli, "load_engine", with_stub_backend(cli.load_engine))

    cli.main(["serve", "--file", local_gguf, "--model-name", "support-router"])

    client = TestClient(served["app"])
    assert client.get("/health").json()["model"] == "support-router"
    assert client.get("/v1/models").json()["models"][0]["name"] == "support-router"
    assert client.post("/v1/systemone", json=REQUEST).json()["model"] == "support-router"


@pytest.mark.parametrize("command", ["ask", "serve"])
@pytest.mark.parametrize("name", ["", "  "])
def test_empty_model_name_is_refused_before_the_model_loads(hub, monkeypatch, capsys, command, name):
    monkeypatch.setattr(cli, "load_engine", lambda args: pytest.fail("the model was loaded"))

    with pytest.raises(SystemExit) as stopped:
        cli.main([command, "--model-name", name])

    assert stopped.value.code == 2
    assert "argument --model-name: expected a name" in capsys.readouterr().err


def test_local_file_with_calibration_option_uses_that_file(hub, local_gguf, tmp_path, capsys):
    calibration = tmp_path / "karar-calibration.json"
    calibration.write_text(json.dumps(KARAR))

    loaded = engine("--file", local_gguf, "--calibration", str(calibration))

    assert loaded.calibration == KARAR
    assert hub == []
    assert "uncalibrated" not in capsys.readouterr().err


def test_local_file_with_explicit_model_uses_that_repos_calibration(hub, local_gguf, capsys):
    loaded = engine("--file", local_gguf, "--model", "eschatialabs/Karar-4B-GGUF")

    assert loaded.calibration == KARAR
    assert loaded.model == "Karar-4B"
    assert hub == [("eschatialabs/Karar-4B-GGUF", "calibration.json", None)]
    assert "uncalibrated" not in capsys.readouterr().err


def test_explicit_default_model_with_a_local_file_still_downloads_its_calibration(hub, local_gguf):
    loaded = engine("--file", local_gguf, "--model", cli.DEFAULT_REPO)

    assert loaded.calibration == DEEM
    assert hub == [(cli.DEFAULT_REPO, "calibration.json", None)]


def test_hub_download_without_options_behaves_as_before(hub, capsys):
    loaded = engine()

    assert hub == [(cli.DEFAULT_REPO, cli.DEFAULT_FILE, None), (cli.DEFAULT_REPO, "calibration.json", None)]
    assert loaded.calibration == DEEM
    assert loaded.model == "Deem-4B"
    assert "uncalibrated" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "options, repo, calibration",
    [
        ([], "eschatialabs/Deem-4B", DEEM),
        (["--model", "eschatialabs/Karar-4B"], "eschatialabs/Karar-4B", KARAR),
    ],
)
def test_hf_loads_model_and_calibration_from_the_same_repo(hub, options, repo, calibration):
    loaded = engine("--backend", "hf", *options)

    assert loaded.backend.path == repo
    assert loaded.backend.revision is None
    assert hub == [(repo, "calibration.json", None)]
    assert loaded.calibration == calibration


@pytest.mark.parametrize("command", ["ask", "serve"])
def test_model_help_names_each_backend_default(command, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--help"])

    assert stop.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "eschatialabs/Deem-4B-GGUF for gguf" in help_text
    assert "eschatialabs/Deem-4B for hf" in help_text


def test_hub_repo_without_calibration_still_loads(hub, capsys):
    loaded = engine("--model", "someone/Other-GGUF", "--file", "other.gguf")

    assert loaded.calibration == {}
    assert loaded.model == "Other"
    err = capsys.readouterr().err
    assert "uncalibrated" in err and "someone/Other-GGUF" in err and "calibration.json" in err


def test_calibration_option_overrides_the_hub_calibration(hub, tmp_path):
    calibration = tmp_path / "mine.json"
    calibration.write_text(json.dumps(KARAR))

    loaded = engine("--calibration", str(calibration))

    assert loaded.calibration == KARAR
    assert hub == [(cli.DEFAULT_REPO, cli.DEFAULT_FILE, None)]


@pytest.mark.parametrize("content", [None, "{ not json", "[1, 2]"])
def test_unreadable_calibration_file_stops_with_a_plain_message(hub, local_gguf, tmp_path, content):
    calibration = tmp_path / "bad.json"
    if content is not None:
        calibration.write_text(content)

    with pytest.raises(SystemExit) as stop:
        engine("--file", local_gguf, "--calibration", str(calibration))

    assert "calibration file" in str(stop.value) and str(calibration) in str(stop.value)


@pytest.mark.parametrize("command", [["serve"], ["ask", "{}"]])
@pytest.mark.parametrize(
    "payload",
    [
        {"temperatures": 5},
        {"temperatures": None},
        {"temperatures": {"default": "1.0"}},
        {"temperatures": {"choice:en": True}},
        {"temperatures": {"default": float("nan")}},
        {"temperatures": {"default": 10**400}},
        {"auto_threshold": 0.9},
        {"auto_threshold": {"choice": False}},
        {"conformal": 0.9},
        {"conformal": {"choice": 0.9}},
        {"conformal": {"choice": {"0.9": "0.5"}}},
        {"conformal": {"choice": {"0.9": True}}},
        {"conformal": {"choice": {"bad": 0.5}}},
        {"conformal": {"choice": {"0.90": 0.5}}},
    ],
)
def test_invalid_calibration_shape_stops_before_the_model_loads(
    hub, monkeypatch, tmp_path, capsys, command, payload
):
    calibration = tmp_path / "bad.json"
    calibration.write_text(json.dumps(payload))

    def fail(*args, **kwargs):
        pytest.fail("the model was loaded")

    monkeypatch.setattr(sys.modules["jevalt.backends.llamacpp"], "LlamaCppBackend", fail)
    monkeypatch.setattr(sys.modules["jevalt.backends.hf"], "HFBackend", fail)
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda *args, **kwargs: pytest.fail("uvicorn ran")
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)

    with pytest.raises(SystemExit) as stop:
        cli.main([command[0], "--calibration", str(calibration), *command[1:]])

    assert stop.value.code == 2
    assert hub == []
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("jevalt: ")
    assert str(calibration) in lines[0] and "Traceback" not in err


@pytest.mark.parametrize(
    "payload",
    [
        {"temperatures": 5},
        {"auto_threshold": 0.9},
        {"conformal": {"choice": {"0.9": "0.5"}}},
        {"temperatures": {"default": True}},
        [1, 2],
    ],
)
def test_hub_calibration_with_wrong_shape_warns_and_runs_uncalibrated(hub, monkeypatch, capsys, payload):
    real = sys.modules["huggingface_hub"].hf_hub_download

    def download(repo, filename, revision=None):
        path = real(repo, filename, revision=revision)
        if filename == "calibration.json":
            with open(path, "w") as fh:
                json.dump(payload, fh)
        return path

    monkeypatch.setattr(sys.modules["huggingface_hub"], "hf_hub_download", download)
    loaded = engine("--model", "eschatialabs/Deem-4B-GGUF", "--file", "deem.gguf")

    assert loaded.calibration == {}
    err = capsys.readouterr().err
    assert "eschatialabs/Deem-4B-GGUF" in err and "calibration.json" in err and "uncalibrated" in err


def test_revision_pins_gguf_and_calibration_downloads(hub):
    loaded = engine("--revision", "abc123")

    assert hub == [(cli.DEFAULT_REPO, cli.DEFAULT_FILE, "abc123"), (cli.DEFAULT_REPO, "calibration.json", "abc123")]
    assert loaded.calibration == DEEM


def test_revision_pins_hf_backend_and_calibration(hub):
    loaded = engine("--backend", "hf", "--revision", "v1.0")

    assert loaded.backend.path == cli.DEFAULT_HF_REPO
    assert loaded.backend.revision == "v1.0"
    assert hub == [(cli.DEFAULT_HF_REPO, "calibration.json", "v1.0")]
    assert loaded.calibration == DEEM


def test_local_file_with_calibration_and_revision_makes_no_hub_calls(hub, local_gguf, tmp_path):
    calibration = tmp_path / "karar-calibration.json"
    calibration.write_text(json.dumps(KARAR))

    loaded = engine("--file", local_gguf, "--calibration", str(calibration), "--revision", "abc123")

    assert loaded.calibration == KARAR
    assert hub == []


def test_malformed_hub_calibration_warns_with_the_cause(hub, monkeypatch, capsys):
    real = sys.modules["huggingface_hub"].hf_hub_download

    def download(repo, filename, revision=None):
        path = real(repo, filename, revision=revision)
        if filename == "calibration.json":
            with open(path, "w") as fh:
                fh.write("{not json")
        return path

    monkeypatch.setattr(sys.modules["huggingface_hub"], "hf_hub_download", download)
    loaded = engine("--model", "eschatialabs/Deem-4B-GGUF", "--file", "deem.gguf")

    assert loaded.calibration == {}
    err = capsys.readouterr().err
    assert "eschatialabs/Deem-4B-GGUF" in err and "Expecting property name" in err and "uncalibrated" in err


@pytest.mark.parametrize("command", [["serve"], ["ask", "{}"]])
def test_model_download_failure_exits_with_one_line(hub, monkeypatch, capsys, command):
    def download(repo, filename, revision=None):
        raise OSError("401 Client Error.\n\nRepository Not Found for url: https://huggingface.co/x")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "hf_hub_download", download)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*command, "--model", "someone/Missing-GGUF", "--file", "missing.gguf"])

    assert exit_info.value.code == 2
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("jevalt: ")
    assert "someone/Missing-GGUF" in lines[0] and "missing.gguf" in lines[0]
    assert "Repository Not Found" in lines[0] and "Traceback" not in err


@pytest.mark.parametrize(
    "options, request_body, expected_hub, sharper",
    [
        ([], REQUEST, [(cli.DEFAULT_REPO, cli.DEFAULT_FILE, None), (cli.DEFAULT_REPO, "calibration.json", None)], False),
        (
            ["--model", "eschatialabs/Karar-4B-GGUF"],
            {**REQUEST, "language": "tr"},
            [("eschatialabs/Karar-4B-GGUF", cli.DEFAULT_FILE, None), ("eschatialabs/Karar-4B-GGUF", "calibration.json", None)],
            True,
        ),
    ],
)
def test_downloaded_calibration_changes_ask_probabilities(
    hub, local_gguf, monkeypatch, capsys, options, request_body, expected_hub, sharper
):
    monkeypatch.setattr(cli, "load_engine", with_stub_backend(cli.load_engine))
    payload = json.dumps(request_body)

    cli.main(["ask", "--file", local_gguf, payload])
    uncalibrated = json.loads(capsys.readouterr().out)["answers"]["team"]["probabilities"]["billing"]

    cli.main(["ask", *options, payload])
    out, err = capsys.readouterr()
    calibrated = json.loads(out)["answers"]["team"]["probabilities"]["billing"]

    assert hub == expected_hub
    assert "uncalibrated" not in err
    assert (calibrated > uncalibrated) if sharper else (calibrated < uncalibrated)


def test_defaults_point_at_canonical_eschatia_repositories():
    assert cli.DEFAULT_REPO == "eschatialabs/Deem-4B-GGUF"
    assert cli.DEFAULT_HF_REPO == "eschatialabs/Deem-4B"
