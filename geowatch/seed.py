import argparse
from pathlib import Path

from sqlalchemy.orm import Session

from geowatch.database import create_database_engine
from geowatch.experiments import import_experiments
from geowatch.schemas import ExperimentSeed


def main() -> None:
    parser = argparse.ArgumentParser(description="Import saved InSAR experiments.")
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("artifacts/insar/experiments.json")
    )
    args = parser.parse_args()
    seed = ExperimentSeed.model_validate_json(args.file.read_bytes())

    engine = create_database_engine()
    try:
        with Session(engine) as session, session.begin():
            imported = import_experiments(session, seed)
    finally:
        engine.dispose()
    print(f"Imported {imported} experiments. Skipped {len(seed.experiments) - imported}.")


if __name__ == "__main__":
    main()
