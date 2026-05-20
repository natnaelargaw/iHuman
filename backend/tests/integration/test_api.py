"""Integration tests for the HTTP API layer.

These tests spin up the full FastAPI application but inject fake adapters
via dependency_overrides — no ONNX models or network required.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.application.detect_person import DetectPersonUseCase
from src.application.detect_prompt import DetectByPromptUseCase
from src.domain.entities import PersonDetectionResult, PromptDetectionResult
from src.infrastructure.container import (
    get_detect_person_use_case,
    get_detect_prompt_use_case,
)
from tests.conftest import make_minimal_jpeg
from tests.unit.application.fakes import (
    FakeImageFetcher,
    FakeImageValidator,
    FakePersonDetector,
    FakePromptableDetector,
)

_PERSON_RESULT = PersonDetectionResult(
    contains_person=True, confidence=0.91, model="fake-yolo", latency_ms=41.2
)
_NO_PERSON_RESULT = PersonDetectionResult(
    contains_person=False, confidence=0.08, model="fake-yolo", latency_ms=35.0
)
_PROMPT_RESULT = PromptDetectionResult(
    matched=True, confidence=0.82, prompt="contains a dog", model="fake-clip", latency_ms=58.1
)


def _make_person_uc(result: PersonDetectionResult = _PERSON_RESULT) -> DetectPersonUseCase:
    return DetectPersonUseCase(
        detector=FakePersonDetector(result),
        image_validator=FakeImageValidator(),
        image_fetcher=FakeImageFetcher(),
    )


def _make_prompt_uc(result: PromptDetectionResult = _PROMPT_RESULT) -> DetectByPromptUseCase:
    return DetectByPromptUseCase(
        detector=FakePromptableDetector(result),
        image_validator=FakeImageValidator(),
    )


# Zero-argument wrappers used as FastAPI dependency overrides.
# FastAPI inspects dependency signatures — a parameter typed with a domain
# dataclass would be treated as a request body, conflicting with the actual
# endpoint body. These closures take no parameters so FastAPI leaves them alone.
def _person_uc_dep() -> DetectPersonUseCase:
    return _make_person_uc()


def _prompt_uc_dep() -> DetectByPromptUseCase:
    return _make_prompt_uc()


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    app.dependency_overrides[get_detect_person_use_case] = _person_uc_dep
    app.dependency_overrides[get_detect_prompt_use_case] = _prompt_uc_dep
    return TestClient(app, raise_server_exceptions=True)


# ── POST /v1/detect/person ────────────────────────────────────────────────────


class TestDetectPersonUpload:
    def test_person_detected(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/person",
            files={"file": ("test.jpg", make_minimal_jpeg(), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["contains_person"] is True
        assert body["confidence"] == 0.91
        assert body["model"] == "fake-yolo"
        assert body["latency_ms"] == 41.2

    def test_no_person_detected(self, client: TestClient) -> None:
        app = create_app()
        app.dependency_overrides[get_detect_person_use_case] = lambda: _make_person_uc(_NO_PERSON_RESULT)
        c = TestClient(app, raise_server_exceptions=True)
        resp = c.post(
            "/v1/detect/person",
            files={"file": ("img.jpg", make_minimal_jpeg(), "image/jpeg")},
        )
        assert resp.status_code == 200
        assert resp.json()["contains_person"] is False

    def test_missing_file_returns_422(self, client: TestClient) -> None:
        resp = client.post("/v1/detect/person")
        assert resp.status_code == 422

    def test_response_schema(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/person",
            files={"file": ("img.jpg", make_minimal_jpeg(), "image/jpeg")},
        )
        body = resp.json()
        assert set(body.keys()) == {"contains_person", "confidence", "model", "latency_ms"}


# ── POST /v1/detect/person/url ────────────────────────────────────────────────


class TestDetectPersonUrl:
    def test_valid_url_returns_result(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/person/url",
            json={"image_url": "https://example.com/image.jpg"},
        )
        assert resp.status_code == 200
        assert resp.json()["contains_person"] is True

    def test_missing_body_returns_422(self, client: TestClient) -> None:
        resp = client.post("/v1/detect/person/url", json={})
        assert resp.status_code == 422

    def test_invalid_url_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/person/url",
            json={"image_url": "not-a-url"},
        )
        assert resp.status_code == 422


# ── POST /v1/detect/prompt ────────────────────────────────────────────────────


class TestDetectByPrompt:
    def test_matched_prompt(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/prompt",
            files={"file": ("img.jpg", make_minimal_jpeg(), "image/jpeg")},
            data={"prompt": "contains a dog"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["matched"] is True
        assert body["confidence"] == 0.82
        assert body["prompt"] == "contains a dog"
        assert body["model"] == "fake-clip"

    def test_missing_prompt_returns_422(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/prompt",
            files={"file": ("img.jpg", make_minimal_jpeg(), "image/jpeg")},
        )
        assert resp.status_code == 422

    def test_missing_file_returns_422(self, client: TestClient) -> None:
        resp = client.post("/v1/detect/prompt", data={"prompt": "a dog"})
        assert resp.status_code == 422

    def test_response_schema(self, client: TestClient) -> None:
        resp = client.post(
            "/v1/detect/prompt",
            files={"file": ("img.jpg", make_minimal_jpeg(), "image/jpeg")},
            data={"prompt": "contains a person"},
        )
        body = resp.json()
        assert set(body.keys()) == {"matched", "confidence", "prompt", "model", "latency_ms"}


# ── GET /health ───────────────────────────────────────────────────────────────


class TestHealth:
    def test_health_returns_200(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code in (200, 503)  # depends on model files

    def test_health_schema(self, client: TestClient) -> None:
        resp = client.get("/health")
        body = resp.json()
        required = {"status", "uptime_seconds", "version", "environment", "models"}
        assert required.issubset(set(body.keys()))

    def test_health_status_values(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.json()["status"] in ("healthy", "degraded", "unhealthy")
