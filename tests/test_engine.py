import math

import pytest

from jevalt.engine import DecisionEngine, detect_language
from jevalt.format import DECISION_TOKEN, Compiled


class StubBackend:
    """First symbol always wins by one logit unless the prompt carries reasoning."""

    name = "stub"

    def __init__(self):
        self.reasoning_calls = 0
        self.logits_calls = 0

    def field_logits(self, text: str, compiled: Compiled):
        self.logits_calls += 1
        boost = 3.0 if "because" in text else 0.0
        return [[1.0 + boost] + [0.0] * (len(f.symbols) - 1) for f in compiled.fields]

    def continue_reasoning(self, prefix: str, max_tokens: int) -> str:
        self.reasoning_calls += 1
        return "The payouts failed because the bank rejected them."

    def count_tokens(self, text: str) -> int:
        return len(text.split())


REQUEST = {
    "state": "Help! My payouts have been failing for 3 days.",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "tech": "bugs", "sales": "deals"}},
        "anger": {"type": "score", "instructions": "How angry?", "criteria": ["calm", "upset", "furious"]},
        "urgent": {"type": "noul", "instructions": "Urgent?"},
    },
}


def test_response_shape_matches_jev():
    out = DecisionEngine(StubBackend(), model="jevalt-test").predict(REQUEST)
    team, anger, urgent = (out["answers"][k] for k in ("team", "anger", "urgent"))
    assert team["choice"] == "billing" and set(team["probabilities"]) == {"billing", "tech", "sales"}
    assert math.isclose(sum(team["probabilities"].values()), 1.0)
    assert anger["legend"] == {"0": "calm", "1": "upset", "2": "furious"}
    expected = sum(float(k) * p for k, p in anger["probabilities"].items())
    assert math.isclose(anger["score"], expected)
    assert set(urgent) == {"type", "noul"} and 0 < urgent["noul"] < 1
    assert "reasoning_mode" not in out


def test_temperature_softens_probabilities():
    raw = DecisionEngine(StubBackend(), model="m").predict(REQUEST)["answers"]["team"]["probabilities"]["billing"]
    hot = DecisionEngine(StubBackend(), model="m", calibration={"temperatures": {"choice:en": 2.0}}).predict(REQUEST)
    assert hot["answers"]["team"]["probabilities"]["billing"] < raw


def test_abstain_reports_unknown_and_keeps_score_on_levels():
    out = DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "abstain": True})
    assert "unknown" in out["answers"]["team"] and "unknown" in out["answers"]["anger"]
    assert "unknown" not in out["answers"]["anger"]["legend"]


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, []])
def test_non_boolean_abstain_rejected(value):
    with pytest.raises(ValueError, match="abstain"):
        DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "abstain": value})


def test_abstain_false_adds_no_unknown():
    out = DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "abstain": False})
    assert "unknown" not in out["answers"]["team"] and "unknown" not in out["answers"]["anger"]


def test_reasoning_on_rescoring_uses_trace():
    backend = StubBackend()
    out = DecisionEngine(backend, model="m").predict({**REQUEST, "reasoning": "on"})
    assert backend.reasoning_calls == 1
    assert out["answers"]["team"]["reasoning"].startswith("The payouts failed")
    assert out["reasoned_fields"] == ["team", "anger", "urgent"]


def test_reasoning_on_scores_once():
    backend = StubBackend()
    out = DecisionEngine(backend, model="m").predict({**REQUEST, "reasoning": "on"})
    assert backend.logits_calls == 1
    assert all("reasoning" in answer for answer in out["answers"].values())


def test_reasoning_off_scores_once():
    backend = StubBackend()
    DecisionEngine(backend, model="m").predict(REQUEST)
    assert backend.logits_calls == 1


def test_reasoning_auto_only_touches_uncertain_fields():
    backend = StubBackend()
    engine = DecisionEngine(backend, model="m", calibration={"auto_threshold": {"choice": 0.99, "score": 0.0, "noul": 0.0}})
    out = engine.predict({**REQUEST, "reasoning": "auto"})
    assert out["reasoned_fields"] == ["team"]
    assert "reasoning" not in out["answers"]["anger"]


class MarkerBackend(StubBackend):
    """Like the real backends, rejects a prompt whose marker count differs from the question count."""

    def __init__(self, trace: str):
        super().__init__()
        self.trace = trace
        self.prompts = []

    def field_logits(self, text: str, compiled: Compiled):
        self.prompts.append(text)
        if text.count(DECISION_TOKEN) != len(compiled.fields):
            raise ValueError("decision marker count does not match the question count")
        return super().field_logits(text, compiled)

    def continue_reasoning(self, prefix: str, max_tokens: int) -> str:
        super().continue_reasoning(prefix, max_tokens)
        return self.trace


@pytest.mark.parametrize("mode", ["on", "auto"])
def test_decision_marker_in_the_trace_does_not_break_rescoring(mode):
    trace = f"I put {DECISION_TOKEN} twice, {DECISION_TOKEN}, because the bank rejected them."
    backend = MarkerBackend(trace)
    calibration = {"auto_threshold": {"choice": 0.99, "score": 0.0, "noul": 0.0}}
    out = DecisionEngine(backend, model="m", calibration=calibration).predict({**REQUEST, "reasoning": mode})
    assert out["answers"]["team"]["choice"] == "billing"
    assert out["answers"]["team"]["reasoning"] == trace


def test_ordinary_trace_reaches_the_prompt_unchanged():
    trace = "The <b>payouts</b> failed because the decision was late."
    backend = MarkerBackend(trace)
    DecisionEngine(backend, model="m").predict({**REQUEST, "reasoning": "on"})
    assert f"<think>\n{trace}\n</think>" in backend.prompts[-1]


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "reasoning": "maybe"})


@pytest.mark.parametrize("text,lang", [("Kargo gelmedi, iade istiyorum", "tr"), ("Die Lieferung ist nicht angekommen", "de"), ("My parcel never arrived", "en"), ("Müşteri ığdır şehrinde", "tr"), ("İÇİN", "tr"), ("İSTİYORUM", "tr"), ("I\u0307ÇI\u0307N", "tr"), ("I WAS BILLED TWICE", "en"), ("DIE LIEFERUNG IST NICHT ANGEKOMMEN", "de")])
def test_language_hint(text, lang):
    assert detect_language(text) == lang


def test_conformal_set_uses_fitted_threshold():
    cal = {"conformal": {"choice": {"0.9": 0.9}}}
    out = DecisionEngine(StubBackend(), model="m", calibration=cal).predict({**REQUEST, "coverage": 0.9})
    team = out["answers"]["team"]
    assert team["set"][0] == team["choice"] and all(1 - team["probabilities"][v] <= 0.9 for v in team["set"])
    assert "set" not in DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "coverage": 0.9})["answers"]["team"]


@pytest.mark.parametrize("value", ["bad", "0.9", -0.1, 1.1, float("nan"), True, [0.9]])
def test_invalid_coverage_rejected_before_scoring(value):
    class NoModel(StubBackend):
        def field_logits(self, text, compiled):
            raise AssertionError("the model must not run for an invalid request")

    with pytest.raises(ValueError, match="coverage"):
        DecisionEngine(NoModel(), model="m").predict({**REQUEST, "coverage": value})


def test_unfitted_coverage_still_rounds_up():
    cal = {"conformal": {"choice": {"0.8": 0.5, "0.9": 0.9}}}
    engine = DecisionEngine(StubBackend(), model="m", calibration=cal)
    assert engine.predict({**REQUEST, "coverage": 0.85})["answers"]["team"]["coverage"] == 0.9
    assert engine.predict({**REQUEST, "coverage": 1})["answers"]["team"]["coverage"] is None
    assert "coverage" not in engine.predict({**REQUEST, "coverage": None})["answers"]["team"]


def test_zero_coverage_returns_set_and_coverage():
    cal = {"conformal": {"choice": {"0.8": 0.5, "0.9": 0.9}}}
    engine = DecisionEngine(StubBackend(), model="m", calibration=cal)
    team = engine.predict({**REQUEST, "coverage": 0})["answers"]["team"]
    assert team["coverage"] == 0.8  # smallest fitted level at or above zero
    assert team["set"] and team["set"][0] == team["choice"]

def test_zero_coverage_without_calibration_reports_null():
    team = DecisionEngine(StubBackend(), model="m").predict({**REQUEST, "coverage": 0})["answers"]["team"]
    assert team["coverage"] is None and "set" not in team


class NoulBackend(StubBackend):
    """Gives the Noul answers no and yes the probabilities 1 - yes and yes."""

    def __init__(self, yes: float):
        super().__init__()
        self.yes = yes

    def field_logits(self, text, compiled):
        logits = {"yes": math.log(self.yes), "no": math.log(1 - self.yes)}
        return [[logits.get(v, 0.0) for v in f.values] for f in compiled.fields]


@pytest.mark.parametrize("yes, expected", [(0.9, ["yes"]), (0.1, ["no"]), (0.6, ["yes", "no"]), (0.4, ["no", "yes"])])
def test_noul_returns_conformal_set(yes, expected):
    cal = {"conformal": {"noul": {"0.9": 0.7}}}
    urgent = DecisionEngine(NoulBackend(yes), model="m", calibration=cal).predict({**REQUEST, "coverage": 0.85})["answers"]["urgent"]
    assert urgent["set"] == expected
    assert urgent["coverage"] == 0.9  # the fitted level, not the requested one
    assert math.isclose(urgent["noul"], yes) and "probabilities" not in urgent


@pytest.mark.parametrize("cal", [
    None,
    {"conformal": {"noul": {"0.8": 0.5}}},
    {"conformal": {"choice": {"0.9": 0.9}, "default": {"0.9": 0.9}}},  # fitted without Noul decisions
])
def test_noul_without_usable_threshold_reports_null_coverage(cal):
    urgent = DecisionEngine(StubBackend(), model="m", calibration=cal).predict({**REQUEST, "coverage": 0.9})["answers"]["urgent"]
    assert urgent["coverage"] is None and "set" not in urgent


def test_omitted_coverage_adds_no_fields():
    team = DecisionEngine(StubBackend(), model="m").predict(REQUEST)["answers"]["team"]
    assert "coverage" not in team and "set" not in team


def test_named_score_levels_count_by_position():
    named = {**REQUEST, "questions": {"stage": {"type": "score", "instructions": "How far?", "criteria": {"niedrig": "low", "mittel": "mid", "hoch": "high"}}}}
    anger = DecisionEngine(StubBackend(), model="m").predict(REQUEST)["answers"]["anger"]
    stage = DecisionEngine(StubBackend(), model="m").predict(named)["answers"]["stage"]
    assert stage["legend"] == {"niedrig": "low", "mittel": "mid", "hoch": "high"}
    assert math.isclose(stage["score"], sum(i * stage["probabilities"][k] for i, k in enumerate(("niedrig", "mittel", "hoch"))))
    assert math.isclose(stage["score"], anger["score"])  # same logits, same positions

def test_default_response_includes_timing_and_omits_reasoned_fields():
    out = DecisionEngine(StubBackend(), model="jevalt-test").predict(REQUEST)
    assert isinstance(out["timing_ms"], float)
    assert out["timing_ms"] >= 0
    assert "reasoning_mode" not in out
    assert "reasoned_fields" not in out


@pytest.mark.parametrize("abstain", [{}, {"abstain": False}])
def test_user_defined_unknown_remains_a_regular_option(abstain):
    request = {
        "state": "A record has a user-defined status.",
        "questions": {
            "status": {"type": "choice", "criteria": {"unknown": "not classified", "ready": "ready"}},
            "stage": {"type": "score", "criteria": {"low": "low", "unknown": "middle", "high": "high"}},
        },
        **abstain,
    }
    answers = DecisionEngine(StubBackend(), model="m").predict(request)["answers"]
    choice, score = answers["status"], answers["stage"]
    assert choice["choice"] == "unknown"
    assert set(choice["probabilities"]) == {"unknown", "ready"}
    assert "unknown" not in choice
    assert score["legend"] == request["questions"]["stage"]["criteria"]
    assert "unknown" not in score
    probs = score["probabilities"]
    assert math.isclose(score["score"], probs["unknown"] + 2 * probs["high"])
