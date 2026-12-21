"""Day 4 dashboard and appointment lifecycle integration tests."""

import os
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as application
from app.extensions import Base
from app.models import Appointment, AuditLog, Doctor, DoctorFeedback, DoctorPatient, Patient, Prediction, Scan, User


class DayFourManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_sessions = application.SessionLocal
        cls.original_csrf = application.app.config.get("WTF_CSRF_ENABLED", True)
        application.app.config["WTF_CSRF_ENABLED"] = False
        cls.tmp = tempfile.TemporaryDirectory()
        cls.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(cls.engine)
        cls.db = sessionmaker(bind=cls.engine, expire_on_commit=False)
        application.SessionLocal = cls.db
        cls.previous_upload = application.app.config["UPLOAD_FOLDER"]
        cls.previous_results = application.RESULTS_FOLDER
        application.app.config["UPLOAD_FOLDER"] = os.path.join(cls.tmp.name, "scans")
        application.RESULTS_FOLDER = os.path.join(cls.tmp.name, "results")
        os.makedirs(application.app.config["UPLOAD_FOLDER"])
        os.makedirs(application.RESULTS_FOLDER)
        with cls.db() as db:
            cls.admin = cls.add_user(db, "admin@day4.test", "admin")
            cls.patient_user = cls.add_user(db, "patient@day4.test", "patient")
            cls.patient = Patient(user_id=cls.patient_user.id, patient_number="P-DAY4", age=48, medical_details="Asthma history")
            cls.doctor_user = cls.add_user(db, "doctor@day4.test", "doctor")
            cls.doctor = Doctor(user_id=cls.doctor_user.id, staff_number="D-DAY4", specialty="Pulmonology")
            db.add_all([cls.patient, cls.doctor])
            db.flush()
            db.add(DoctorPatient(doctor_id=cls.doctor.id, patient_id=cls.patient.id, assigned_by_user_id=cls.admin.id))
            scan = Scan(patient_id=cls.patient.id, storage_key="scan.png", original_filename="scan.png", sha256="b"*64, status="completed")
            db.add(scan)
            db.flush()
            cls.prediction = Prediction(scan_id=scan.id, predicted_class="Lung_Nodule", confidence=94.2,
                medgemma_summary="Review scan with clinician.", recommendations=["Compare prior imaging."],
                gradcam_storage_key="gradcam.jpg", status="completed")
            db.add(cls.prediction)
            db.commit()

    @staticmethod
    def add_user(db, email, role):
        user = User(email=email, name=role.title()+" User", role=role)
        user.set_password("DayFourTest-Password!")
        db.add(user)
        db.flush()
        return user

    @classmethod
    def tearDownClass(cls):
        application.SessionLocal = cls.original_sessions
        application.app.config["WTF_CSRF_ENABLED"] = cls.original_csrf
        application.app.config["UPLOAD_FOLDER"] = cls.previous_upload
        application.RESULTS_FOLDER = cls.previous_results
        cls.engine.dispose()
        cls.tmp.cleanup()

    def setUp(self):
        self.client = application.app.test_client()

    def test_csrf_protection_rejects_mutations_without_token(self):
        application.app.config["WTF_CSRF_ENABLED"] = True
        try:
            page=self.client.get("/")
            token=re.search(rb'name="csrf-token" content="([^"]+)"',page.data).group(1).decode()
            payload={"name":"CSRF Patient","email":"csrf.patient@test.example","password":"CSRF-Password-123!","age":39}
            self.assertEqual(self.client.post("/register",json=payload).status_code,400)
            response=self.client.post("/register",json=payload,headers={"X-CSRFToken":token})
            self.assertEqual(response.status_code,200,response.get_data(as_text=True))
        finally:
            application.app.config["WTF_CSRF_ENABLED"] = False

    def login(self, email):
        response = self.client.post("/login", json={"email": email, "password": "DayFourTest-Password!"})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))

    def test_three_dashboards_render_role_specific_information(self):
        self.login("patient@day4.test")
        patient = self.client.get("/dashboard")
        self.assertEqual(patient.status_code, 200)
        self.assertIn(b"Personal and medical details", patient.data)
        self.assertIn(b"Asthma history", patient.data)
        self.client.post("/logout")
        self.login("doctor@day4.test")
        doctor = self.client.get("/dashboard")
        self.assertEqual(doctor.status_code, 302)
        doctor = self.client.get("/doctor/dashboard")
        self.assertEqual(doctor.status_code, 200)
        self.assertIn(b"Assigned patients and scan history", doctor.data)
        self.assertIn(b"Grad-CAM", doctor.data)
        self.client.post("/logout")
        self.login("admin@day4.test")
        admin = self.client.get("/admin/dashboard")
        self.assertEqual(admin.status_code, 200)
        for label in (b"Approve", b"Assign doctor", b"Appointment report", b"Recent audit log"):
            self.assertIn(label, admin.data)

    def test_full_appointment_status_lifecycle_and_required_reschedule_reason(self):
        self.login("patient@day4.test")
        start = (datetime.now(timezone.utc)+timedelta(days=5)).replace(second=0,microsecond=0)
        starts = start.strftime("%Y-%m-%dT%H:%M")
        response = self.client.post("/appointments", data={"doctor_id": self.doctor.id, "starts_at": starts, "reason": "Review recent scan"})
        self.assertEqual(response.status_code, 302)
        with self.db() as db:
            appointment = db.scalar(select(Appointment).order_by(Appointment.id.desc()))
            self.assertEqual(appointment.status, "Pending")
            appointment_id = appointment.id
        self.client.post("/logout")
        self.login("doctor@day4.test")
        self.assertIn(b"Pending", self.client.get("/doctor/dashboard").data)
        self.client.post(f"/doctor/appointments/{appointment_id}/action", data={"action":"approve"})
        with self.db() as db: self.assertEqual(db.get(Appointment,appointment_id).status,"Approved")
        proposed=(start+timedelta(days=2)).strftime("%Y-%m-%dT%H:%M")
        invalid=self.client.post(f"/doctor/appointments/{appointment_id}/action", data={"action":"reschedule","new_datetime":proposed,"reschedule_reason":""})
        self.assertEqual(invalid.status_code,302)
        with self.db() as db: self.assertEqual(db.get(Appointment,appointment_id).status,"Approved")
        self.client.post(f"/doctor/appointments/{appointment_id}/action", data={"action":"reschedule","new_datetime":proposed,"reschedule_reason":"Clinic schedule change"})
        with self.db() as db:
            appointment=db.get(Appointment,appointment_id)
            self.assertEqual(appointment.status,"Reschedule Requested")
            self.assertEqual(appointment.reschedule_reason,"Clinic schedule change")
            self.assertIsNotNone(appointment.proposed_starts_at)
        self.client.post("/logout")
        self.login("patient@day4.test")
        self.assertIn(b"Confirm proposed time",self.client.get("/dashboard").data)
        self.client.post(f"/appointments/{appointment_id}/confirm-reschedule")
        with self.db() as db: self.assertEqual(db.get(Appointment,appointment_id).status,"Approved")
        self.client.post("/logout")
        self.login("doctor@day4.test")
        self.client.post(f"/doctor/appointments/{appointment_id}/action",data={"action":"complete"})
        with self.db() as db:
            appointment=db.get(Appointment,appointment_id)
            self.assertEqual(appointment.status,"Completed")
            self.assertEqual(appointment.starts_at.replace(tzinfo=timezone.utc),start+timedelta(days=2))
            self.assertIsNotNone(db.scalar(select(AuditLog.id).where(AuditLog.target_id==str(appointment_id))))

    def test_cancel_and_reject_appointment_requests(self):
        start=(datetime.now(timezone.utc)+timedelta(days=8)).replace(second=0,microsecond=0)
        self.login("patient@day4.test")
        for index in range(2):
            self.client.post("/appointments",data={"doctor_id":self.doctor.id,"starts_at":(start+timedelta(days=index)).strftime("%Y-%m-%dT%H:%M"),"reason":"Consultation request"})
        with self.db() as db:
            ids=[a.id for a in db.scalars(select(Appointment).order_by(Appointment.id.desc()).limit(2)).all()]
        self.client.post(f"/appointments/{ids[0]}/cancel",data={"reason":"Patient requested cancellation"})
        self.client.post("/logout")
        self.login("doctor@day4.test")
        self.client.post(f"/doctor/appointments/{ids[1]}/action",data={"action":"reject"})
        with self.db() as db:
            self.assertEqual(db.get(Appointment,ids[0]).status,"Cancelled")
            self.assertEqual(db.get(Appointment,ids[1]).status,"Rejected")

    def test_doctor_feedback_and_admin_approval_disable_assignment(self):
        self.login("doctor@day4.test")
        response=self.client.post(f"/doctor/predictions/{self.prediction.id}/feedback",data={"clinical_comments":"Review margins.","final_feedback":"Follow up with clinician."})
        self.assertEqual(response.status_code,302)
        with self.db() as db:
            feedback=db.scalar(select(DoctorFeedback).where(DoctorFeedback.prediction_id==self.prediction.id))
            self.assertEqual(feedback.final_feedback,"Follow up with clinician.")
        self.client.post("/logout")
        self.login("admin@day4.test")
        self.client.post("/admin/doctors",data={"name":"New Clinician","email":"pending@day4.test","specialty":"Radiology","password":"StrongTemporary-Password!"})
        with self.db() as db:
            new_doc=db.scalar(select(Doctor).join(User).where(User.email=="pending@day4.test"))
            self.assertEqual(new_doc.approval_status,"Pending Approval")
            new_id=new_doc.id
            user_id=new_doc.user_id
        pending=self.client.post("/login",json={"email":"pending@day4.test","password":"StrongTemporary-Password!"})
        self.assertEqual(pending.status_code,401)
        self.client.post(f"/admin/doctors/{new_id}/approve")
        approved=self.client.post("/login",json={"email":"pending@day4.test","password":"StrongTemporary-Password!"})
        self.assertEqual(approved.status_code,200)
        self.client.post("/logout")
        self.login("admin@day4.test")
        self.client.post("/admin/assignments",data={"patient_id":self.patient.id,"doctor_id":new_id})
        self.client.post(f"/admin/users/{user_id}/disable")
        with self.db() as db:
            self.assertFalse(db.get(User,user_id).is_active)
            self.assertTrue(db.scalar(select(DoctorPatient.id).where(DoctorPatient.patient_id==self.patient.id,DoctorPatient.doctor_id==new_id)))


if __name__ == "__main__":
    unittest.main()
