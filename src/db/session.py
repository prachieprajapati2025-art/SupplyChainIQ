"""Database engine, session factory, and lifecycle helpers (SQLite + PostgreSQL ready)."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from src.db.base import Base
from src.utils.config import Settings, get_settings


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create the parent folder for file-backed SQLite databases if missing."""
    parsed = make_url(database_url)
    db_path = parsed.database
    if not db_path or db_path == ":memory:":
        return
    Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    """Enforce foreign-key constraints on every SQLite connection."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_db_engine(
    database_url: str | None = None,
    echo: bool | None = None,
    settings: Settings | None = None,
) -> Engine:
    """Build a SQLAlchemy Engine configured for SQLite or PostgreSQL."""
    cfg = settings or get_settings()
    url = database_url or cfg.database_url
    sql_echo = cfg.sql_echo if echo is None else echo

    if url.startswith("sqlite"):
        _ensure_sqlite_parent_dir(url)
        engine = create_engine(
            url,
            echo=sql_echo,
            connect_args={"check_same_thread": False},
        )
        _enable_sqlite_foreign_keys(engine)
        return engine

    return create_engine(
        url,
        echo=sql_echo,
        pool_pre_ping=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy 2.x session factory bound to the given engine."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def session_scope(
    session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of database operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine | None = None) -> Engine:
    """Create all registered ORM tables if they do not already exist."""
    # Import models to guarantee they are registered on Base.metadata before create_all.
    import src.db.models  # noqa: F401

    target_engine = engine or create_db_engine()
    Base.metadata.create_all(bind=target_engine)
    return target_engine


def get_db() -> Generator[Session, None, None]:
    """FastAPI-compatible dependency yielding a managed database session."""
    engine = create_db_engine()
    session_factory = create_session_factory(engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
