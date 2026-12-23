from typing import Any

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from geowatch.database import Base


class DatasetSplit(Base):
    __tablename__ = "dataset_splits"

    version: Mapped[str] = mapped_column(String(100), primary_key=True)
    dataset_name: Mapped[str]
    dataset_version: Mapped[str]
    positive_class: Mapped[str]
    seed: Mapped[int]
    train_count: Mapped[int]
    validation_count: Mapped[int]
    test_count: Mapped[int]
    test_positive_count: Mapped[int]
    excluded_count: Mapped[int]


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String(100), unique=True)
    split_version: Mapped[str] = mapped_column(ForeignKey("dataset_splits.version"))
    source: Mapped[str]
    model: Mapped[str] = mapped_column(index=True)
    architecture: Mapped[str]
    model_version: Mapped[str | None]
    status: Mapped[str]
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONB)
    test_metrics: Mapped[dict[str, float] | None] = mapped_column(JSONB(none_as_null=True))
    test_average_precision_summary: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB(none_as_null=True)
    )


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    __table_args__ = (
        UniqueConstraint("experiment_id", "seed", name="uq_experiment_runs_experiment_seed"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    seed: Mapped[int]
    best_epoch: Mapped[int]
    validation_average_precision: Mapped[float]
    validation_average_precision_by_epoch: Mapped[list[float] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    test_metrics: Mapped[dict[str, float]] = mapped_column(JSONB)
