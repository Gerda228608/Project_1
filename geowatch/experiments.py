from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from geowatch.models import DatasetSplit, Experiment, ExperimentRun
from geowatch.schemas import (
    AveragePrecisionSummary,
    ComparisonEntry,
    ExperimentMetrics,
    ExperimentSeed,
    ExperimentSummary,
    ModelComparison,
    RunMetrics,
    TestMetrics,
)


DEFAULT_SPLIT = "checkpoint3-deduplicated-v1"


def describe_experiment(experiment: Experiment, dataset_version: str) -> ExperimentSummary:
    return ExperimentSummary(
        id=experiment.id,
        key=experiment.key,
        model=experiment.model,
        architecture=experiment.architecture,
        model_version=experiment.model_version,
        status=experiment.status,
        parameters=experiment.parameters,
        source=experiment.source,
        dataset_version=dataset_version,
        split_version=experiment.split_version,
    )


def list_experiments(
    session: Session, *, model: str | None, limit: int, offset: int
) -> list[ExperimentSummary]:
    statement = select(Experiment, DatasetSplit.dataset_version).join(DatasetSplit)
    if model is not None:
        statement = statement.where(Experiment.model == model)
    rows = session.execute(statement.order_by(Experiment.id).limit(limit).offset(offset))
    return [describe_experiment(experiment, dataset_version) for experiment, dataset_version in rows]


def get_experiment_metrics(session: Session, experiment_id: int) -> ExperimentMetrics | None:
    row = session.execute(
        select(Experiment, DatasetSplit.dataset_version)
        .join(DatasetSplit)
        .where(Experiment.id == experiment_id)
    ).one_or_none()
    if row is None:
        return None

    experiment, dataset_version = row
    runs = session.scalars(
        select(ExperimentRun)
        .where(ExperimentRun.experiment_id == experiment_id)
        .order_by(ExperimentRun.seed)
    )
    return ExperimentMetrics(
        experiment=describe_experiment(experiment, dataset_version),
        test_metrics=TestMetrics.model_validate(experiment.test_metrics)
        if experiment.test_metrics is not None else None,
        test_average_precision_summary=AveragePrecisionSummary.model_validate(
            experiment.test_average_precision_summary
        ) if experiment.test_average_precision_summary is not None else None,
        runs=[RunMetrics.model_validate(run, from_attributes=True) for run in runs],
    )


def delete_experiment(session: Session, experiment_id: int) -> bool:
    deleted_id = session.scalar(
        delete(Experiment).where(Experiment.id == experiment_id).returning(Experiment.id)
    )
    return deleted_id is not None


def compare_models(session: Session, split_version: str) -> ModelComparison | None:
    split = session.get(DatasetSplit, split_version)
    if split is None:
        return None

    experiments = session.scalars(select(Experiment).where(Experiment.split_version == split_version))
    entries = []
    for experiment in experiments:
        if experiment.test_average_precision_summary is not None:
            summary = AveragePrecisionSummary.model_validate(experiment.test_average_precision_summary)
            ap, run_count, sample_std = summary.mean, summary.run_count, summary.sample_std
        elif experiment.test_metrics is not None:
            metrics = TestMetrics.model_validate(experiment.test_metrics)
            ap, run_count, sample_std = metrics.average_precision, 1, None
        else:
            continue
        entries.append(
            ComparisonEntry(
                experiment_id=experiment.id,
                model=experiment.model,
                architecture=experiment.architecture,
                model_version=experiment.model_version,
                average_precision=ap,
                run_count=run_count,
                sample_std=sample_std,
            )
        )
    return ModelComparison(
        dataset_version=split.dataset_version,
        split_version=split.version,
        positive_class=split.positive_class,
        test_count=split.test_count,
        models=sorted(entries, key=lambda entry: (-entry.average_precision, entry.experiment_id)),
    )


def import_experiments(session: Session, seed: ExperimentSeed) -> int:
    """Insert new experiments with their runs in the caller's transaction."""
    split = seed.split
    session.execute(
        insert(DatasetSplit)
        .values(
            **split.model_dump(),
            dataset_name=seed.dataset.name,
            dataset_version=seed.dataset.version,
            positive_class=seed.dataset.positive_class,
        )
        .on_conflict_do_nothing(index_elements=[DatasetSplit.version])
    )

    imported = 0
    for experiment in seed.experiments:
        experiment_id = session.scalar(
            insert(Experiment)
            .values(
                **experiment.model_dump(exclude={"runs"}, exclude_none=True),
                source=seed.source,
                split_version=split.version,
            )
            .on_conflict_do_nothing(index_elements=[Experiment.key])
            .returning(Experiment.id)
        )
        if experiment_id is None:
            continue
        session.add_all(
            ExperimentRun(experiment_id=experiment_id, **run.model_dump(exclude_none=True))
            for run in experiment.runs
        )
        imported += 1
    return imported
