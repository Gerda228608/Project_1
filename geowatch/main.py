import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from geowatch.auth import load_auth_settings
from geowatch.database import create_database_engine
from geowatch.insar import load_model
from geowatch.routes import router


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "insar" / "hgb.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_database_engine()
    app.state.engine = engine
    try:
        app.state.auth = load_auth_settings()
        app.state.insar_model = load_model(Path(os.getenv("INSAR_MODEL_PATH") or DEFAULT_MODEL))
        yield
    finally:
        engine.dispose()


app = FastAPI(title="GeoWatch API", version="0.1.0", lifespan=lifespan)
app.include_router(router)
