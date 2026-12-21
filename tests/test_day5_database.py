"""SQLite schema and appointment-constraint migration tests."""

import importlib
import sqlite3
import tempfile
import unittest

from sqlalchemy import URL, create_engine
from sqlalchemy.exc import IntegrityError

from app.db import DATABASE_PATH, engine
from app.extensions import Base
from app.models import Appointment, Doctor, Patient, User


class DayFiveDatabaseTests(unittest.TestCase):
    def test_live_database_has_required_tables(self):
        connection = sqlite3.connect(DATABASE_PATH)
        try:
            names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            connection.close()
        required = {"users", "patients", "doctors", "scans", "predictions", "doctor_feedback", "appointments", "notifications", "audit_logs"}
        self.assertTrue(required.issubset(names))

    def test_migration_preserves_legacy_appointments_and_adds_database_checks(self):
        module = importlib.import_module("app.db")
        with tempfile.TemporaryDirectory() as directory:
            test_engine = create_engine(URL.create("sqlite", database=f"{directory}/migration.db"))
            with test_engine.begin() as connection:
                connection.exec_driver_sql("CREATE TABLE patients (id INTEGER PRIMARY KEY)")
                connection.exec_driver_sql("CREATE TABLE doctors (id INTEGER PRIMARY KEY)")
                connection.exec_driver_sql("INSERT INTO patients VALUES (1)")
                connection.exec_driver_sql("INSERT INTO doctors VALUES (1)")
                connection.exec_driver_sql("""
                    CREATE TABLE appointments (
                        id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL, doctor_id INTEGER NOT NULL,
                        starts_at DATETIME NOT NULL, ends_at DATETIME NOT NULL,
                        status VARCHAR(24) NOT NULL, reason VARCHAR(500) NOT NULL DEFAULT '',
                        proposed_starts_at DATETIME, proposed_ends_at DATETIME,
                        reschedule_reason TEXT, cancellation_reason TEXT,
                        FOREIGN KEY(patient_id) REFERENCES patients(id),
                        FOREIGN KEY(doctor_id) REFERENCES doctors(id)
                    )
                """)
                connection.exec_driver_sql("INSERT INTO appointments VALUES (1,1,1,'2030-01-02 10:00','2030-01-02 10:30','scheduled','visit',NULL,NULL,NULL,NULL)")
            old_engine = module.engine
            module.engine = test_engine
            try:
                module.migrate_appointment_constraints()
                with test_engine.begin() as connection:
                    row = connection.exec_driver_sql("SELECT id,status,reason FROM appointments").one()
                    self.assertEqual(tuple(row), (1, "Pending", "visit"))
                    with self.assertRaises(IntegrityError):
                        connection.exec_driver_sql("UPDATE appointments SET status='Unknown' WHERE id=1")
                    with self.assertRaises(IntegrityError):
                        connection.exec_driver_sql("UPDATE appointments SET ends_at=starts_at WHERE id=1")
            finally:
                module.engine = old_engine
                test_engine.dispose()


if __name__ == "__main__":
    unittest.main()
