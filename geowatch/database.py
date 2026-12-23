import os

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


def database_url() -> URL:
    load_dotenv()
    value = os.getenv("DATABASE_URL")
    if not value:
        host = os.getenv("POSTGRES_HOST")
        password = os.getenv("POSTGRES_PASSWORD")
        if not host or not password:
            raise RuntimeError("Set DATABASE_URL or provide POSTGRES_HOST and POSTGRES_PASSWORD")
        return URL.create(
            "postgresql+psycopg",
            username=os.getenv("POSTGRES_USER", "geowatch"),
            password=password,
            host=host,
            database=os.getenv("POSTGRES_DB", "geowatch"),
        )
    url = make_url(value)
    if url.drivername != "postgresql+psycopg":
        raise RuntimeError("DATABASE_URL must use postgresql+psycopg")
    return url


def create_database_engine() -> Engine:
    return create_engine(
        database_url(),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )
