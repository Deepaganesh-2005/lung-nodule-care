"""Role-aware SQLAlchemy models. Includes clinical records and appointment scheduling."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, CheckConstraint, Date, DateTime, Float, ForeignKey, Index,
    Integer, JSON, String, Text, UniqueConstraint, event, select,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates
from flask_login import UserMixin

from app.extensions import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(UserMixin, Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role IN ('patient','doctor','admin')", name="ck_users_role"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="patient")
    session_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    name: Mapped[str] = mapped_column(String(160), default="")
    patient: Mapped["Patient | None"] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan")
    doctor: Mapped["Doctor | None"] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan")
    notifications: Mapped[list["Notification"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    audit_logs: Mapped[list["AuditLog"]] = relationship(back_populates="actor", foreign_keys="AuditLog.actor_user_id")

    def set_password(self, password: str) -> None:
        from werkzeug.security import generate_password_hash
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        from werkzeug.security import check_password_hash
        return check_password_hash(self.password_hash, password)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    patient_number: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    date_of_birth: Mapped[datetime | None] = mapped_column(Date, nullable=True)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    medical_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    user: Mapped[User] = relationship(back_populates="patient")
    scans: Mapped[list["Scan"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    doctor_links: Mapped[list["DoctorPatient"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    appointments: Mapped[list["Appointment"]] = relationship(back_populates="patient")


class Doctor(Base):
    __tablename__ = "doctors"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    staff_number: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    specialty: Mapped[str | None] = mapped_column(String(120), nullable=True)
    approval_status: Mapped[str] = mapped_column(String(32), default="Approved")
    user: Mapped[User] = relationship(back_populates="doctor")
    patient_links: Mapped[list["DoctorPatient"]] = relationship(back_populates="doctor", cascade="all, delete-orphan")
    feedback: Mapped[list["DoctorFeedback"]] = relationship(back_populates="doctor")
    appointments: Mapped[list["Appointment"]] = relationship(back_populates="doctor")


class DoctorPatient(Base):
    __tablename__ = "doctor_patients"
    __table_args__ = (UniqueConstraint("doctor_id", "patient_id", name="uq_doctor_patient"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id", ondelete="CASCADE"))
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    assigned_by_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    doctor: Mapped[Doctor] = relationship(back_populates="patient_links")
    patient: Mapped[Patient] = relationship(back_populates="doctor_links")


class Scan(Base):
    __tablename__ = "scans"
    __table_args__ = (Index("ix_scans_patient_created", "patient_id", "created_at"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(24), default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    patient: Mapped[Patient] = relationship(back_populates="scans")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="scan", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("predicted_class IS NULL OR predicted_class IN ('Healthy','Lung_Nodule')", name="ck_prediction_class"),
        CheckConstraint("confidence IS NULL OR confidence BETWEEN 0 AND 100", name="ck_prediction_confidence"),
        Index("ix_predictions_status_created", "status", "created_at"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), index=True)
    predicted_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    medgemma_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    medgemma_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    recommendations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(120), nullable=True)
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    gradcam_storage_key: Mapped[str | None] = mapped_column(String(512), unique=True, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="queued")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    scan: Mapped[Scan] = relationship(back_populates="predictions")
    feedback: Mapped[list["DoctorFeedback"]] = relationship(back_populates="prediction", cascade="all, delete-orphan")


class DoctorFeedback(Base):
    __tablename__ = "doctor_feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id", ondelete="RESTRICT"), index=True)
    notes: Mapped[str] = mapped_column(Text)
    clinical_comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    prediction: Mapped[Prediction] = relationship(back_populates="feedback")
    doctor: Mapped[Doctor] = relationship(back_populates="feedback")


class Appointment(Base):
    __tablename__ = "appointments"
    __table_args__ = (
        CheckConstraint("status IN ('Pending','Approved','Reschedule Requested','Rejected','Completed','Cancelled')", name="ck_appointment_status"),
        CheckConstraint("ends_at > starts_at", name="ck_appointment_time_order"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    doctor_id: Mapped[int] = mapped_column(ForeignKey("doctors.id", ondelete="RESTRICT"))
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(32), default="Pending")
    reason: Mapped[str] = mapped_column(String(500), default="")
    proposed_starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    proposed_ends_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reschedule_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancellation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    patient: Mapped[Patient] = relationship(back_populates="appointments")
    doctor: Mapped[Doctor] = relationship(back_populates="appointments")

    @validates("status")
    def validate_status(self, _key, value):
        allowed = {"Pending", "Approved", "Reschedule Requested", "Rejected", "Completed", "Cancelled"}
        if value not in allowed:
            raise ValueError("Unsupported appointment status.")
        if value == "Reschedule Requested" and (not self.proposed_starts_at or not self.reschedule_reason):
            raise ValueError("A proposed date/time and reason are required to request rescheduling.")
        return value


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    message: Mapped[str] = mapped_column(String(1000))
    category: Mapped[str] = mapped_column(String(32), default="system")
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    user: Mapped[User] = relationship(back_populates="notifications")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_actor_created", "actor_user_id", "created_at"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    actor_user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action: Mapped[str] = mapped_column(String(120))
    target_type: Mapped[str | None] = mapped_column(String(80), nullable=True)
    target_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor: Mapped[User | None] = relationship(back_populates="audit_logs", foreign_keys=[actor_user_id])


@event.listens_for(DoctorFeedback, "before_insert")
@event.listens_for(DoctorFeedback, "before_update")
def require_assigned_doctor(_mapper, connection, feedback):
    scan_id = connection.execute(select(Prediction.scan_id).where(Prediction.id == feedback.prediction_id)).scalar_one_or_none()
    if scan_id is None:
        return
    patient_id = connection.execute(select(Scan.patient_id).where(Scan.id == scan_id)).scalar_one_or_none()
    assigned = connection.execute(select(DoctorPatient.id).where(DoctorPatient.doctor_id == feedback.doctor_id, DoctorPatient.patient_id == patient_id)).scalar_one_or_none()
    if assigned is None:
        raise ValueError("Doctor must be assigned to the patient before adding feedback.")


@event.listens_for(Patient, "before_insert")
def require_patient_role(_mapper, connection, patient):
    user_role = connection.execute(select(User.role).where(User.id == patient.user_id)).scalar_one_or_none()
    if user_role != "patient":
        raise ValueError("Patient profiles require a patient account.")


@event.listens_for(Doctor, "before_insert")
def require_doctor_role(_mapper, connection, doctor):
    user_role = connection.execute(select(User.role).where(User.id == doctor.user_id)).scalar_one_or_none()
    if user_role != "doctor":
        raise ValueError("Doctor profiles require a doctor account.")
