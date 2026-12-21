"""SQLAlchemy storage, SQLite upgrades and a one-time local PostgreSQL import."""

import os
import sqlite3
from contextlib import contextmanager

from sqlalchemy import URL, create_engine, event, select, inspect, text, func
from sqlalchemy.engine import make_url
from datetime import datetime, timezone
from sqlalchemy.orm import sessionmaker

from app.extensions import Base
from app.models import Patient, User

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCE = os.path.abspath(os.environ.get("LUNG_INSTANCE", os.path.join(ROOT, "instance")))
os.makedirs(INSTANCE, exist_ok=True)
DATABASE_PATH = os.path.join(INSTANCE, "hospital.db")
LEGACY_DATABASE_PATH = os.path.join(ROOT, "users.db")

url = make_url(os.environ["DATABASE_URL"]) if os.environ.get("DATABASE_URL") else URL.create("sqlite", database=DATABASE_PATH)
if url.drivername == "postgresql":
    url = url.set(drivername="postgresql+psycopg")
if url.get_backend_name() == "postgresql" and url.host not in ("127.0.0.1", "localhost", "::1"):
    raise RuntimeError("Only a local PostgreSQL server is supported.")
if url.get_backend_name() not in {"sqlite", "postgresql"}:
    raise RuntimeError("Choose SQLite or PostgreSQL.")
options = {"check_same_thread": False, "timeout": 20} if url.get_backend_name() == "sqlite" else {"options": "-c timezone=UTC"}
engine = create_engine(url, connect_args=options, pool_pre_ping=True, hide_parameters=True)


@event.listens_for(engine, "connect")
def enable_foreign_keys(connection, _record):
    if engine.dialect.name != "sqlite":
        return
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def initialize_database():
    Base.metadata.create_all(engine)
    migrate_additive_columns()
    if engine.dialect.name == "sqlite":
        migrate_appointment_constraints()
        if not os.environ.get("LUNG_INSTANCE") and not os.environ.get("DATABASE_URL"):
            migrate_legacy_accounts()
    elif os.environ.get("LUNG_IMPORT_LOCAL") == "1" and os.path.isfile(DATABASE_PATH):
        import_sqlite_once(DATABASE_PATH)


def import_sqlite_once(path):
    """Copy an existing local DB only into an empty PostgreSQL database, atomically."""
    source = create_engine("sqlite://", creator=lambda: sqlite3.connect(f"file:{path}?mode=ro", uri=True))
    try:
        with engine.begin() as dest, source.connect() as src:
            dest.exec_driver_sql("SELECT pg_advisory_xact_lock(4851064)")
            tables = Base.metadata.sorted_tables
            if any(dest.scalar(select(t.c.id).limit(1)) is not None for t in tables):
                return
            src.exec_driver_sql("BEGIN")
            if src.exec_driver_sql("PRAGMA foreign_key_check").first():
                raise RuntimeError("Repair SQLite foreign keys before importing records.")
            for table in tables:
                existing = {c["name"] for c in inspect(src).get_columns(table.name)}
                columns = [c for c in table.c if c.name in existing]
                records = src.execute(select(*columns)).mappings()
                for batch in records.partitions(250):
                    rows = []
                    for record in batch:
                        values = {k: v.replace(tzinfo=timezone.utc) if isinstance(v, datetime) and v.tzinfo is None else v
                                  for k, v in record.items()}
                        rows.append(values)
                    dest.execute(table.insert(), rows)
                count = select(func.count()).select_from(table)
                if src.scalar(count) != dest.scalar(count):
                    raise RuntimeError("Import count mismatch in " + table.name)
                maximum = dest.scalar(select(func.max(table.c.id)))
                if maximum:
                    dest.execute(text("SELECT setval(pg_get_serial_sequence(:name, 'id'), :value, true)"),
                                 {"name": table.name, "value": maximum})
    finally:
        source.dispose()


def migrate_additive_columns():
    """Upgrade known earlier local schemas without replacing records."""
    columns = {
        "users": {"session_version": "INTEGER NOT NULL DEFAULT 1"},
        "patients": {"medical_details": "TEXT"},
        "doctors": {"approval_status": "VARCHAR(32) NOT NULL DEFAULT 'Approved'"},
        "predictions": {"medgemma_status": "VARCHAR(24)", "medgemma_summary": "TEXT", "recommendations": "JSON"},
        "doctor_feedback": {"clinical_comments": "TEXT", "final_feedback": "TEXT"},
        "appointments": {
            "reason": "VARCHAR(500) NOT NULL DEFAULT ''",
            "proposed_starts_at": "DATETIME", "proposed_ends_at": "DATETIME",
            "reschedule_reason": "TEXT", "cancellation_reason": "TEXT",
        },
    }
    if engine.dialect.name == "postgresql":
        columns = {name: columns[name] for name in ("users", "predictions")}
    with engine.begin() as connection:
        for table, definitions in columns.items():
            present = {row["name"] for row in inspect(connection).get_columns(table)}
            for column, sql_type in definitions.items():
                if column not in present:
                    connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")


def migrate_appointment_constraints():
    """Rebuild the appointment table to enforce the supported states in SQLite."""
    with engine.connect() as connection:
        create_sql = connection.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='appointments'"
        ).scalar_one()
        if "ck_appointment_status" in create_sql and "ck_appointment_time_order" in create_sql:
            return

        invalid = connection.exec_driver_sql(
            "SELECT id, status FROM appointments WHERE status NOT IN "
            "('Pending','Approved','Reschedule Requested','Rejected','Completed','Cancelled','scheduled')"
        ).fetchall()
        if invalid:
            raise RuntimeError(
                "Appointment migration found unsupported existing statuses. "
                "Review those rows before migrating."
            )

        connection.commit()
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        connection.commit()
        try:
            with connection.begin():
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                connection.exec_driver_sql("""
                    CREATE TABLE appointments_new (
                        id INTEGER NOT NULL PRIMARY KEY,
                        patient_id INTEGER NOT NULL,
                        doctor_id INTEGER NOT NULL,
                        starts_at DATETIME NOT NULL,
                        ends_at DATETIME NOT NULL,
                        status VARCHAR(32) NOT NULL DEFAULT 'Pending'
                            CONSTRAINT ck_appointment_status CHECK
                            (status IN ('Pending','Approved','Reschedule Requested','Rejected','Completed','Cancelled')),
                        reason VARCHAR(500) NOT NULL DEFAULT '',
                        proposed_starts_at DATETIME,
                        proposed_ends_at DATETIME,
                        reschedule_reason TEXT,
                        cancellation_reason TEXT,
                        CONSTRAINT ck_appointment_time_order CHECK (ends_at > starts_at),
                        FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
                        FOREIGN KEY(doctor_id) REFERENCES doctors(id) ON DELETE RESTRICT
                    )
                """)
                connection.exec_driver_sql("""
                    INSERT INTO appointments_new (
                        id, patient_id, doctor_id, starts_at, ends_at, status, reason,
                        proposed_starts_at, proposed_ends_at, reschedule_reason, cancellation_reason
                    )
                    SELECT id, patient_id, doctor_id, starts_at, ends_at,
                        CASE status WHEN 'scheduled' THEN 'Pending' ELSE status END,
                        reason, proposed_starts_at, proposed_ends_at, reschedule_reason, cancellation_reason
                    FROM appointments
                """)
                connection.exec_driver_sql("DROP TABLE appointments")
                connection.exec_driver_sql("ALTER TABLE appointments_new RENAME TO appointments")
                if connection.exec_driver_sql("PRAGMA foreign_key_check(appointments)").first():
                    raise RuntimeError("Appointment migration found invalid foreign-key references.")
        finally:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")


def migrate_legacy_accounts():
    """Copy legacy accounts and password hashes, leaving users.db untouched."""
    if not os.path.isfile(LEGACY_DATABASE_PATH):
        return
    source = sqlite3.connect(f"file:{LEGACY_DATABASE_PATH}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    try:
        rows = source.execute("SELECT id, name, email, password, age FROM users").fetchall()
    finally:
        source.close()
    with session_scope() as session:
        for row in rows:
            email = row["email"].strip().casefold()
            if session.scalar(select(User.id).where(User.email == email)):
                continue
            user = User(name=row["name"], email=email, role="patient", password_hash=row["password"])
            session.add(user)
            session.flush()
            session.add(Patient(user_id=user.id, patient_number=f"LEGACY-{row['id']}", age=row["age"]))

