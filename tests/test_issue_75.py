import pytest
from jevalt.engine import DecisionEngine
from tests.test_engine import StubBackend, REQUEST

class ReasoningStubBackend(StubBackend):
    def continue_reasoning(self, prefix, max_tokens):
        return "<decision> Reasoning trace with a fake marker."

@pytest.mark.parametrize("mode", ["on", "auto"])
def test_reasoning_with_literal_marker_in_trace(mode):
    backend = ReasoningStubBackend()
    engine = DecisionEngine(backend, model="m")
    req = {**REQUEST, "reasoning": mode}
    if mode == "auto":
        engine.calibration = {"auto_threshold": {"choice": 1.0, "score": 1.0, "noul": 1.0}}
    
    out = engine.predict(req)
    assert "team" in out["answers"]
    assert "reasoning" in out["answers"]["team"]
    assert "<decision>" in out["answers"]["team"]["reasoning"]