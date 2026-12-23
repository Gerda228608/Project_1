"""Create dataset splits, experiments and experiment runs."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001_experiments"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_splits",
        sa.Column("version", sa.String(100), primary_key=True),
        sa.Column("dataset_name", sa.String(), nullable=False),
        sa.Column("dataset_version", sa.String(), nullable=False),
        sa.Column("positive_class", sa.String(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("train_count", sa.Integer(), nullable=False),
        sa.Column("validation_count", sa.Integer(), nullable=False),
        sa.Column("test_count", sa.Integer(), nullable=False),
        sa.Column("test_positive_count", sa.Integer(), nullable=False),
        sa.Column("excluded_count", sa.Integer(), nullable=False),
    )
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key", sa.String(100), nullable=False, unique=True),
        sa.Column(
            "split_version", sa.String(100), sa.ForeignKey("dataset_splits.version"), nullable=False
        ),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("architecture", sa.String(), nullable=False),
        sa.Column("model_version", sa.String()),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("parameters", JSONB(), nullable=False),
        sa.Column("test_metrics", JSONB(none_as_null=True)),
        sa.Column("test_average_precision_summary", JSONB(none_as_null=True)),
    )
    op.create_index("ix_experiments_model", "experiments", ["model"])
    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.Integer(),
            sa.ForeignKey("experiments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("best_epoch", sa.Integer(), nullable=False),
        sa.Column("validation_average_precision", sa.Float(), nullable=False),
        sa.Column("validation_average_precision_by_epoch", JSONB(none_as_null=True)),
        sa.Column("test_metrics", JSONB(), nullable=False),
        sa.UniqueConstraint("experiment_id", "seed", name="uq_experiment_runs_experiment_seed"),
    )


def downgrade() -> None:
    op.drop_table("experiment_runs")
    op.drop_index("ix_experiments_model", table_name="experiments")
    op.drop_table("experiments")
    op.drop_table("dataset_splits")
