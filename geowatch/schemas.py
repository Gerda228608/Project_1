from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr


class ServiceInfo(BaseModel):
    name: str
    track: Literal["research"]
    description: str
    dataset_version: str
    models: list[str]


class HealthStatus(BaseModel):
    status: Literal["ok", "unavailable"]
    database: Literal["ready", "unavailable"]


class SeedSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SeedDataset(SeedSchema):
    name: str
    version: str
    positive_class: str


class SeedSplit(SeedSchema):
    version: str = Field(min_length=1, max_length=100)
    seed: int
    train_count: int = Field(ge=0)
    validation_count: int = Field(ge=0)
    test_count: int = Field(ge=0)
    test_positive_count: int = Field(ge=0)
    excluded_count: int = Field(ge=0)


Score = Annotated[float, Field(ge=0, le=1)]


class TestMetrics(SeedSchema):
    average_precision: Score
    roc_auc: Score
    precision: Score | None = None
    recall: Score | None = None
    f1: Score | None = None
    decision_threshold: Score | None = None


class AveragePrecisionSummary(SeedSchema):
    run_count: int = Field(gt=0)
    mean: Score
    sample_std: Score


class RunMetrics(SeedSchema):
    seed: int
    best_epoch: int = Field(gt=0)
    validation_average_precision: Score
    validation_average_precision_by_epoch: list[Score] | None = None
    test_metrics: TestMetrics


class SeedExperiment(SeedSchema):
    key: str = Field(min_length=1, max_length=100)
    model: str
    architecture: str
    model_version: str | None = None
    status: Literal["completed"]
    parameters: dict[str, JsonValue]
    test_metrics: TestMetrics | None = None
    test_average_precision_summary: AveragePrecisionSummary | None = None
    runs: list[RunMetrics] = Field(default_factory=list)


class ExperimentSeed(SeedSchema):
    schema_version: Literal[1]
    source: str
    dataset: SeedDataset
    split: SeedSplit
    experiments: list[SeedExperiment] = Field(min_length=1)


class ExperimentSummary(BaseModel):
    id: int
    key: str
    model: str
    architecture: str
    model_version: str | None
    status: str
    parameters: dict[str, JsonValue]
    source: str
    dataset_version: str
    split_version: str


class ExperimentMetrics(BaseModel):
    experiment: ExperimentSummary
    test_metrics: TestMetrics | None
    test_average_precision_summary: AveragePrecisionSummary | None
    runs: list[RunMetrics]


class ComparisonEntry(BaseModel):
    experiment_id: int
    model: str
    architecture: str
    model_version: str | None
    average_precision: Score
    run_count: int
    sample_std: Score | None = None


class ModelComparison(BaseModel):
    dataset_version: str
    split_version: str
    positive_class: str
    test_count: int
    models: list[ComparisonEntry]


class ForwardPrediction(BaseModel):
    model_version: str
    label: Literal["deformation", "noise"]
    deformation_score: Score


class ErrorResponse(BaseModel):
    detail: str


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
