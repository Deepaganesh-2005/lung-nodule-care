"""Isolated integration tests for Day 3 auth, roles, and record ownership."""

import os
import tempfile
import unittest
from io import BytesIO

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as application
from app.extensions import Base
from app.models import (
    AuditLog, Doctor, DoctorPatient, Notification, Patient, Prediction,
    Scan, User,
)


class DayThreeAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_sessions = application.SessionLocal
        cls.original_csrf = application.app.config.get("WTF_CSRF_ENABLED", True)
        application.app.config["WTF_CSRF_ENABLED"] = False
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(cls.engine)
        cls.sessions = sessionmaker(bind=cls.engine, expire_on_commit=False)
        application.SessionLocal = cls.sessions
        cls.old_upload = application.app.config["UPLOAD_FOLDER"]
        cls.old_results = application.RESULTS_FOLDER
        application.app.config["UPLOAD_FOLDER"] = os.path.join(cls.temp.name, "scans")
        application.RESULTS_FOLDER = os.path.join(cls.temp.name, "results")
        os.makedirs(application.app.config["UPLOAD_FOLDER"])
        os.makedirs(application.RESULTS_FOLDER)
        for filename in ("private-test.png", "gradcam-private.jpg"):
            with open(os.path.join(application.app.config["UPLOAD_FOLDER"], filename), "wb") as placeholder:
                placeholder.write(b"test")
        with cls.sessions() as db:
            cls.patient1 = cls._user(db, "patient1@test.example", "patient")
            cls.profile1 = Patient(user_id=cls.patient1.id, patient_number="P-TEST-1", age=40)
            cls.patient2 = cls._user(db, "patient2@test.example", "patient")
            cls.profile2 = Patient(user_id=cls.patient2.id, patient_number="P-TEST-2", age=50)
            cls.doctor_user = cls._user(db, "doctor@test.example", "doctor")
            cls.doctor = Doctor(user_id=cls.doctor_user.id, staff_number="D-TEST-1", specialty="Pulmonology")
            cls.admin = cls._user(db, "admin@test.example", "admin")
            db.add_all([cls.profile1, cls.profile2, cls.doctor, cls.admin])
            db.flush()
            db.add(DoctorPatient(doctor_id=cls.doctor.id, patient_id=cls.profile1.id, assigned_by_user_id=cls.admin.id))
            cls.scan = Scan(patient_id=cls.profile1.id, storage_key="private-test.png", original_filename="private-test.png", sha256="a" * 64, status="completed")
            db.add(cls.scan)
            db.flush()
            cls.prediction = Prediction(scan_id=cls.scan.id, predicted_class="Lung_Nodule", confidence=91.2, status="completed", gradcam_storage_key="gradcam-private.jpg")
            db.add(cls.prediction)
            db.commit()

    @staticmethod
    def _user(db, email, role):
        user = User(email=email, name=role.title(), role=role)
        user.set_password("TestPassword-123!")
        db.add(user)
        db.flush()
        return user

    @classmethod
    def tearDownClass(cls):
        application.SessionLocal = cls.original_sessions
        application.app.config["WTF_CSRF_ENABLED"] = cls.original_csrf
        application.app.config["UPLOAD_FOLDER"] = cls.old_upload
        application.RESULTS_FOLDER = cls.old_results
        cls.engine.dispose()
        cls.temp.cleanup()

    def login(self, email):
        response = self.client.post("/login", json={"email": email, "password": "TestPassword-123!"})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))

    def setUp(self):
        self.client = application.app.test_client()

    def test_patient_registration_creates_patient_only_with_hashed_password(self):
        response = self.client.post("/register", json={
            "name": "New Patient", "email": "new.patient@test.example",
            "password": "AnotherPassword-456!", "age": 35, "role": "admin",
        })
        self.assertEqual(response.status_code, 200)
        with self.sessions() as db:
            user = db.scalar(select(User).where(User.email == "new.patient@test.example"))
            self.assertEqual(user.role, "patient")
            self.assertNotEqual(user.password_hash, "AnotherPassword-456!")
            self.assertTrue(user.check_password("AnotherPassword-456!"))
            self.assertIsNotNone(user.patient)

    def test_patient_data_is_owner_scoped(self):
        self.login("patient1@test.example")
        self.assertEqual(self.client.get("/api/patient/predictions/%d" % self.prediction.id).status_code, 200)
        image_response = self.client.get("/private/private-test.png")
        self.assertEqual(image_response.status_code, 200)
        image_response.close()
        self.client.post("/logout")
        self.login("patient2@test.example")
        self.assertEqual(self.client.get("/api/patient/predictions/%d" % self.prediction.id).status_code, 404)
        self.assertEqual(self.client.get("/private/private-test.png").status_code, 404)

    def test_doctor_access_is_assignment_scoped(self):
        self.login("doctor@test.example")
        self.assertEqual(self.client.get("/doctor/dashboard").status_code, 200)
        self.assertEqual(self.client.get("/api/patient/scans").status_code, 403)
        self.assertEqual(self.client.get("/api/doctor/scans").get_json()["scans"][0]["id"], self.scan.id)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 403)
        self.assertEqual(self.client.get("/api/admin/users").status_code, 403)
        image_response = self.client.get("/private/private-test.png")
        self.assertEqual(image_response.status_code, 200)
        image_response.close()
        self.client.post("/logout")
        with self.sessions() as db:
            other_user = self._user(db, "other.doctor@test.example", "doctor")
            other = Doctor(user_id=other_user.id, staff_number="D-TEST-2")
            db.add(other)
            db.commit()
        self.login("other.doctor@test.example")
        self.assertEqual(self.client.get("/private/private-test.png").status_code, 404)

    def test_admin_and_logout_permissions(self):
        self.login("admin@test.example")
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 200)
        self.assertTrue(self.client.get("/api/admin/users").get_json()["users"])
        self.assertEqual(self.client.get("/api/patient/scans").status_code, 403)
        self.assertEqual(self.client.get("/doctor/dashboard").status_code, 403)
        self.assertEqual(self.client.post("/logout").status_code, 200)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 302)

    def test_login_rejects_wrong_password_and_anonymous_sensitive_access(self):
        self.assertEqual(self.client.post("/login", json={"email": "patient1@test.example", "password": "wrong"}).status_code, 401)
        self.assertEqual(self.client.post("/predict").status_code, 401)
        self.assertEqual(self.client.get("/private/private-test.png").status_code, 302)

    def test_prediction_upload_persists_scan_prediction_notification_and_audit(self):
        self.login("patient1@test.example")
        previous = application.get_medgemma_recommendation
        application.get_medgemma_recommendation = lambda *a, **k: {
            "summary": "Test summary", "recommendations": ["Review with clinician"], "status": "generated"
        }
        try:
            image_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Lung_CT_Class_Dataset", "Lung_CT_Class_Dataset", "Lung_Nodule", "nodule_00001.png")
            if not os.path.isfile(image_path):
                image_path = os.path.join(os.path.dirname(__file__), "fixtures", "Lung_Nodule", "nodule_00001.png")
            with open(image_path, "rb") as image:
                response = self.client.post("/predict", data={"file": (BytesIO(image.read()), "nodule_00001.png")}, content_type="multipart/form-data")
        finally:
            application.get_medgemma_recommendation = previous
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual(body["prediction"], "Lung Nodule Detected")
        self.assertGreaterEqual(float(body["confidence"].rstrip("%")), 0)
        self.assertLessEqual(float(body["confidence"].rstrip("%")), 100)
        self.assertTrue(body["gradcam_image"])
        self.assertEqual(body["medgemma_status"], "generated")
        self.assertTrue(body["medgemma_summary"])
        self.assertTrue(body["recommendations"])
        self.assertTrue(body["database_prediction_id"])
        gradcam_response = self.client.get(body["gradcam_image"])
        self.assertEqual(gradcam_response.status_code, 200)
        gradcam_response.close()
        with self.sessions() as db:
            prediction = db.get(Prediction, body["database_prediction_id"])
            self.assertEqual(prediction.scan.patient.user_id, self.patient1.id)
            self.assertTrue(db.scalar(select(Notification.id).where(Notification.user_id == self.patient1.id)))
            self.assertTrue(db.scalar(select(AuditLog.id).where(AuditLog.action == "prediction_completed")))
        self.assertEqual(self.client.get("/result").status_code, 200)

    def test_oversized_upload_is_rejected_with_413(self):
        self.login("patient1@test.example")
        previous_limit = application.app.config["MAX_CONTENT_LENGTH"]
        application.app.config["MAX_CONTENT_LENGTH"] = 1024
        try:
            response = self.client.post(
                "/predict",
                data={"file": (BytesIO(b"x" * 2048), "large.png")},
                content_type="multipart/form-data",
            )
        finally:
            application.app.config["MAX_CONTENT_LENGTH"] = previous_limit
        self.assertEqual(response.status_code, 413)
        self.assertIn("upload limit", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
