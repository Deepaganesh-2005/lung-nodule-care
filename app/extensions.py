"""Shared SQLAlchemy registry for the hospital application."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
