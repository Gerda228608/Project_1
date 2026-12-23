import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from geowatch.main import app


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "insar"
METRICS_PATH = "/experiments/2/metrics"
DELETE_PATH = "/experiments/2"


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["name"] == "GeoWatch"
    assert response.json()["track"] == "research"
    assert "InSAR" in response.json()["description"]


def test_experiment_metrics(client):
    response = client.get(METRICS_PATH)
    assert response.status_code == 200
    data = response.json()
    assert data["experiment"]["dataset_version"] == "test-v1"
    assert data["experiment"]["parameters"] == {"max_iter": 20}
    assert data["test_metrics"]["average_precision"] == 0.9


@pytest.mark.parametrize("query", ["limit=0", "offset=-1", "limit=wrong"])
def test_invalid_pagination(client, query):
    assert client.get(f"/experiments?{query}").status_code == 422


def test_filtered_pagination(client):
    ids_by_page = []
    for offset in (0, 1, 2):
        response = client.get("/experiments", params={"model": "test-hgb", "limit": 1, "offset": offset})
        assert response.status_code == 200
        ids_by_page.append([row["id"] for row in response.json()])
    assert ids_by_page == [[2], [3], []]
    assert client.get("/experiments?model=unknown").json() == []


def test_model_comparison(client):
    response = client.get("/models/compare")
    assert response.status_code == 200
    ranking = response.json()
    assert ranking["dataset_version"] == "test-v1"
    assert [row["average_precision"] for row in ranking["models"]] == [0.9, 0.7, 0.6]


def test_forward(client):
    expected = json.loads((ARTIFACTS / "demo.json").read_text(encoding="utf-8"))["expected"]
    with (ARTIFACTS / "demo.tif").open("rb") as patch:
        response = client.post("/forward", files={"file": ("demo.tif", patch, "image/tiff")})
    assert response.status_code == 200
    result = response.json()
    assert result["label"] == expected["label"]
    assert result["model_version"] == expected["model_version"]
    assert result["deformation_score"] == pytest.approx(expected["deformation_score"], abs=1e-12)
    assert client.post("/forward").status_code == 422


def test_login_rejects_bad_credentials(client, credentials):
    response = client.post("/auth/token", json={**credentials, "password": "wrong"})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize("token_kind", ["missing", "malformed", "bad_signature", "expired"])
def test_invalid_token_leaves_experiment_intact(client, credentials, token_kind):
    headers = {}
    if token_kind != "missing":
        token = "not-a-token"
        if token_kind in {"bad_signature", "expired"}:
            now = datetime.now(timezone.utc)
            expired = token_kind == "expired"
            secret = os.environ["JWT_SECRET"] if expired else "a-different-key-used-only-by-tests"
            token = jwt.encode(
                {
                    "sub": credentials["username"],
                    "iss": "geowatch",
                    "iat": now - timedelta(minutes=5),
                    "exp": now + timedelta(minutes=-1 if expired else 1),
                },
                secret,
                algorithm="HS256",
            )
        headers = {"Authorization": f"Bearer {token}"}
    before = client.get(METRICS_PATH)
    assert before.status_code == 200
    denied = client.delete(DELETE_PATH, headers=headers)
    assert denied.status_code == 401
    assert denied.headers["WWW-Authenticate"] == "Bearer"
    after = client.get(METRICS_PATH)
    assert after.status_code == 200
    assert after.json() == before.json()


def test_authorized_deletion_survives_app_restart(credentials, database):
    with TestClient(app) as client:
        login = client.post("/auth/token", json=credentials)
        assert login.status_code == 200
        assert login.json()["token_type"] == "bearer"
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert client.delete(DELETE_PATH, headers=headers).status_code == 204
        assert client.get(METRICS_PATH).status_code == 404

    with TestClient(app) as restarted_client:
        assert restarted_client.get(METRICS_PATH).status_code == 404
        remaining = restarted_client.get("/experiments")
        assert remaining.status_code == 200
        assert [row["id"] for row in remaining.json()] == [1, 3]
