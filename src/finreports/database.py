from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from finreports.config import DB_URL, PROCESSED_DIR, DATA_DIR
from finreports.models import Base


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_engine(db_url: str = DB_URL):
    _ensure_dirs()
    return create_engine(db_url, echo=False)


def init_db(db_url: str = DB_URL) -> None:
    """Create all tables if they don't exist yet."""
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)


_SessionFactory = None


def _get_session_factory(db_url: str = DB_URL) -> sessionmaker:
    global _SessionFactory
    if _SessionFactory is None:
        engine = get_engine(db_url)
        _SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)
    return _SessionFactory


@contextmanager
def get_session(db_url: str = DB_URL) -> Session:
    """Context manager that yields a SQLAlchemy session and handles commit/rollback."""
    factory = _get_session_factory(db_url)
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
