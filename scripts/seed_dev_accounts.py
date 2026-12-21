"""Create disposable local patient, doctor, and admin accounts."""

import os
import secrets
import sys
import uuid

if os.environ.get("APP_ENV", "development").lower() == "production":
    raise SystemExit("Refusing to seed development accounts in production.")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import select

from app.db import SessionLocal, initialize_database
from app.models import Doctor, Patient, User


initialize_database()
specs = [
    ("patient.dev@example.test", "Development Patient", "patient"),
    ("doctor.dev@example.test", "Development Doctor", "doctor"),
    ("admin.dev@example.test", "Development Admin", "admin"),
]

with SessionLocal() as db_session:
    for email, name, role in specs:
        user = db_session.scalar(select(User).where(User.email == email))
        if user:
            print(f"Already exists: {email} ({role}). Existing password unchanged.")
            continue
        password = secrets.token_urlsafe(18)
        user = User(email=email, name=name, role=role)
        user.set_password(password)
        db_session.add(user)
        db_session.flush()
        if role == "patient":
            db_session.add(Patient(user_id=user.id, patient_number=f"DEV-P-{uuid.uuid4().hex[:10].upper()}", age=45))
        elif role == "doctor":
            db_session.add(Doctor(user_id=user.id, staff_number=f"DEV-D-{uuid.uuid4().hex[:10].upper()}", specialty="Pulmonology"))
        print(f"{role}: {email}  temporary password: {password}")
    db_session.commit()
