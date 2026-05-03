"""SQLite engine + session factory. Call init_db() once at startup."""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, Session
from ..config import DB_PATH
from .models import Base

_engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
_Session = sessionmaker(bind=_engine, future=True, expire_on_commit=False)


def _add_missing_columns() -> None:
    # Lightweight migration: SQLAlchemy's create_all() never alters existing
    # tables, so older aiops.db files lose data when the model evolves. Here
    # we walk every declared table and ALTER TABLE ... ADD COLUMN for any
    # column the live SQLite schema is missing. SQLite supports this for
    # nullable / defaulted columns, which covers everything in our models.
    inspector = inspect(_engine)
    existing_tables = set(inspector.get_table_names())
    with _engine.begin() as conn:
        for table_name, table in Base.metadata.tables.items():
            if table_name not in existing_tables:
                continue
            live_cols = {c["name"] for c in inspector.get_columns(table_name)}
            for col in table.columns:
                if col.name in live_cols:
                    continue
                col_type = col.type.compile(dialect=_engine.dialect)
                stmt = f'ALTER TABLE "{table_name}" ADD COLUMN "{col.name}" {col_type}'
                conn.execute(text(stmt))


def init_db() -> None:
    Base.metadata.create_all(_engine)
    _add_missing_columns()


def session() -> Session:
    return _Session()
