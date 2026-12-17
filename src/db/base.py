"""SQLAlchemy 2.x DeclarativeBase with portable constraint naming conventions."""

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase


# Naming convention ensures consistent constraint names across SQLite and PostgreSQL,
# which is required for clean Alembic schema migrations.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for all SupplyChainIQ ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
