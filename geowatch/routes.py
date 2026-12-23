import logging
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from geowatch.auth import AuthenticatedUser, issue_token
from geowatch.experiments import (
    DEFAULT_SPLIT,
    compare_models,
    delete_experiment,
    get_experiment_metrics,
    list_experiments,
)
from geowatch.insar import InvalidPatch, predict
from geowatch.models import Experiment
from geowatch.schemas import (
    ErrorResponse,
    ExperimentMetrics,
    ExperimentSummary,
    ForwardPrediction,
    HealthStatus,
    LoginRequest,
    ModelComparison,
    ServiceInfo,
    TokenResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)
MAX_PATCH_BYTES = 1024 * 1024


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_session)]
ExperimentId = Annotated[int, Path(gt=0, le=2**31 - 1)]


@router.get("/info")
def info() -> ServiceInfo:
    return ServiceInfo(
        name="GeoWatch",
        track="research",
        description="Результаты экспериментов по классификации следов землетрясений на InSAR-патчах.",
        dataset_version="zenodo:15382562",
        models=["LogisticRegression", "HistGradientBoosting", "CNN"],
    )


@router.get("/health", responses={503: {"model": HealthStatus, "description": "Database unavailable"}})
def health(response: Response, session: DatabaseSession) -> HealthStatus:
    try:
        session.execute(select(Experiment.id).limit(1))
    except SQLAlchemyError as error:
        logger.warning("Database readiness check failed (%s)", type(error).__name__)
        response.status_code = 503
        return HealthStatus(status="unavailable", database="unavailable")

    return HealthStatus(status="ok", database="ready")


@router.get("/experiments")
def experiments(
    session: DatabaseSession,
    model: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    limit: Annotated[int, Query(gt=0, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
) -> list[ExperimentSummary]:
    """Эксперименты по возрастанию ID. Фильтр по модели применяется до пагинации."""
    return list_experiments(session, model=model, limit=limit, offset=offset)


@router.get(
    "/experiments/{experiment_id}/metrics",
    responses={404: {"model": ErrorResponse, "description": "Experiment not found"}},
)
def experiment_metrics(
    experiment_id: ExperimentId, session: DatabaseSession
) -> ExperimentMetrics:
    """Тестовые метрики, результаты запусков и доступная история по эпохам."""
    metrics = get_experiment_metrics(session, experiment_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return metrics


@router.post(
    "/auth/token",
    responses={401: {"model": ErrorResponse, "description": "Invalid username or password"}},
)
def auth_token(credentials: LoginRequest, request: Request, response: Response) -> TokenResponse:
    """Получить JWT на 30 минут. В Swagger UI токен можно передать через Authorize."""
    token = issue_token(
        request.app.state.auth, credentials.username, credentials.password.get_secret_value()
    )
    response.headers["Cache-Control"] = "no-store"
    return TokenResponse(access_token=token)


@router.delete(
    "/experiments/{experiment_id}",
    status_code=204,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid bearer token"},
        404: {"model": ErrorResponse, "description": "Experiment not found"},
    },
)
def remove_experiment(
    experiment_id: ExperimentId, _user: AuthenticatedUser, session: DatabaseSession
) -> Response:
    """Удалить эксперимент и его запуски из базы данных."""
    with session.begin():
        if not delete_experiment(session, experiment_id):
            raise HTTPException(status_code=404, detail="Experiment not found")
    return Response(status_code=204)


@router.get(
    "/models/compare",
    responses={404: {"model": ErrorResponse, "description": "Dataset split not found"}},
)
def model_comparison(
    session: DatabaseSession,
    split_version: Annotated[str, Query(min_length=1, max_length=100)] = DEFAULT_SPLIT,
) -> ModelComparison:
    """Сравнение по Average Precision на одном тестовом разбиении."""
    comparison = compare_models(session, split_version)
    if comparison is None:
        raise HTTPException(status_code=404, detail="Dataset split not found")
    return comparison


@router.post(
    "/forward",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid TIFF patch"},
        413: {"model": ErrorResponse, "description": "Patch exceeds 1 MiB"},
    },
)
def forward(
    request: Request,
    file: Annotated[UploadFile, File(description="Однокадровый TIFF, 224 × 224, 8 бит, серый")],
) -> ForwardPrediction:
    """Оценка класса deformation моделью HistGradientBoosting."""
    if file.size is not None and file.size > MAX_PATCH_BYTES:
        raise HTTPException(status_code=413, detail="TIFF patch must not exceed 1 MiB")
    try:
        prediction = predict(request.app.state.insar_model, file.file)
    except InvalidPatch as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return ForwardPrediction.model_validate(prediction, from_attributes=True)
