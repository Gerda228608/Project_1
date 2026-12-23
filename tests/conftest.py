import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from geowatch.database import create_database_engine
from geowatch.experiments import DEFAULT_SPLIT, import_experiments
from geowatch.main import app
from geowatch.schemas import (
    ExperimentSeed,
    SeedDataset,
    SeedExperiment,
    SeedSplit,
    TestMetrics,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def credentials(monkeypatch):
    login = {"username": "test-admin", "password": "test-only-password"}
    monkeypatch.setenv("AUTH_USERNAME", login["username"])
    monkeypatch.setenv("AUTH_PASSWORD", login["password"])
    monkeypatch.setenv("JWT_SECRET", uuid4().hex + uuid4().hex)
    monkeypatch.setenv("INSAR_MODEL_PATH", str(ROOT / "artifacts/insar/hgb.joblib"))
    return login


@pytest.fixture
def database(monkeypatch):
    address = os.getenv("TEST_DATABASE_URL")
    if not address:
        pytest.fail("Set TEST_DATABASE_URL to a PostgreSQL connection for tests.")
    url = make_url(address)
    schema = f"geowatch_test_{uuid4().hex}"
    admin_engine = create_engine(url)
    test_url = url.update_query_dict({"options": f"-csearch_path={schema}"})
    try:
        with admin_engine.begin() as connection:
            connection.execute(CreateSchema(schema))
        try:
            monkeypatch.setenv("DATABASE_URL", test_url.render_as_string(hide_password=False))
            command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
            populate_test_experiments()
            yield
        finally:
            with admin_engine.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True))
    finally:
        admin_engine.dispose()


def populate_test_experiments():
    seed = ExperimentSeed(
        schema_version=1,
        source="pytest fixture",
        dataset=SeedDataset(name="Synthetic InSAR", version="test-v1", positive_class="deformation"),
        split=SeedSplit(
            version=DEFAULT_SPLIT,
            seed=42,
            train_count=10,
            validation_count=5,
            test_count=4,
            test_positive_count=2,
            excluded_count=0,
        ),
        experiments=[
            SeedExperiment(
                key=f"test-{index}",
                model=model,
                architecture="Test model",
                status="completed",
                parameters={"max_iter": index * 10},
                test_metrics=TestMetrics(average_precision=ap, roc_auc=0.8),
            )
            for index, (model, ap) in enumerate(
                [("test-logreg", 0.6), ("test-hgb", 0.9), ("test-hgb", 0.7)], start=1
            )
        ],
    )
    engine = create_database_engine()
    try:
        with Session(engine) as session, session.begin():
            import_experiments(session, seed)
    finally:
        engine.dispose()


@pytest.fixture
def client(credentials, database):
    with TestClient(app) as test_client:
        yield test_client
