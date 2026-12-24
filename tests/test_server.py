import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import jevalt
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


def test_openapi_version_matches_package():
    r = client().get("/openapi.json")
    assert r.status_code == 200
    assert r.json()["info"]["version"] == jevalt.__version__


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


class BlockingEngine:
    """Engine whose decode waits for `release`, and which records overlapping decodes."""

    model = "JevAlt-test"
    backend = StubBackend()

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.active = self.most_active = 0

    def predict(self, body):
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        self.started.set()
        released = self.release.wait(2)
        self.release.set()  # after one timeout, let the other decodes through
        time.sleep(0.05)
        self.active -= 1
        return {"released": released}


def test_health_responds_and_decodes_do_not_overlap():
    engine = BlockingEngine()

    async def run():
        transport = httpx.ASGITransport(app=create_app(engine))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            # More requests than the framework's shared thread pool has threads.
            decodes = [asyncio.create_task(c.post("/v1/systemone", json=REQUEST)) for _ in range(45)]
            assert await asyncio.to_thread(engine.started.wait, 2)
            health = await asyncio.wait_for(c.get("/health"), 1)
            waiting = not any(d.done() for d in decodes)
            engine.release.set()
            return health, waiting, await asyncio.gather(*decodes)

    health, waiting, answers = asyncio.run(run())
    assert health.status_code == 200 and waiting
    assert all(a.json() == {"released": True} for a in answers)
    assert engine.most_active == 1
