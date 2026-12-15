import json

import pytest
from fastapi.testclient import TestClient

from jevalt.engine import DecisionEngine
from jevalt.server import create_app

from .test_engine import REQUEST, StubBackend


def client(**kw):
    return TestClient(create_app(DecisionEngine(StubBackend(), model="JevAlt-test"), **kw))


def test_systemone_roundtrip():
    r = client().post("/v1/systemone", json={**REQUEST, "model": "jev-latest"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "JevAlt-test" and set(body["answers"]) == {"team", "anger", "urgent"}


def test_validation_error_is_422():
    assert client().post("/v1/systemone", json={"state": "x", "questions": {}}).status_code == 422
    bad = {"state": "x", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {}}}}
    assert client().post("/v1/systemone", json=bad).status_code == 422


@pytest.mark.parametrize("body", [["state"], "state", 1, None])
def test_non_object_json_is_422(body):
    r = client().post("/v1/systemone", content=json.dumps(body), headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"] == "body must be a JSON object"


def test_non_boolean_abstain_is_422():
    for value in ("false", 1):
        r = client().post("/v1/systemone", json={**REQUEST, "abstain": value})
        assert r.status_code == 422 and "abstain" in r.text
    assert client().post("/v1/systemone", json={**REQUEST, "abstain": False}).status_code == 200


def test_invalid_coverage_is_422():
    for value in ("bad", -0.1, 1.1):
        r = client().post("/v1/systemone", json={**REQUEST, "coverage": value})
        assert r.status_code == 422 and "coverage" in r.text
    assert client().post("/v1/systemone", json={**REQUEST, "coverage": 0.9}).status_code == 200


def test_bearer_key_enforced():
    c = client(api_key="s3cret")
    assert c.post("/v1/systemone", json=REQUEST).status_code == 401
    assert c.post("/v1/systemone", json=REQUEST, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_private_network_preflight():
    r = client().options("/v1/systemone", headers={"Origin": "https://jevoss.mertkayacs.com", "Access-Control-Request-Method": "POST", "Access-Control-Request-Private-Network": "true"})
    assert r.headers.get("access-control-allow-private-network") == "true"
