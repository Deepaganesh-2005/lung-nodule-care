"""Local release regression tests with session cookies, CSRF and isolated records."""
from io import BytesIO
from pathlib import Path
import json
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from requests import ConnectionError
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as portal
from app.extensions import Base
from app.models import User, Patient, Doctor, DoctorPatient, Prediction, Scan, AuditLog


class LocalReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        engine = create_engine("sqlite://", poolclass=StaticPool)
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.db = sessionmaker(engine, expire_on_commit=False)
        self.enter_patch(patch.object(portal, "SessionLocal", self.db))
        self.enter_patch(patch.dict(portal.app.config, UPLOAD_FOLDER=tmp.name, WTF_CSRF_ENABLED=True))
        self.enter_patch(patch.object(portal, "login_failures", {}))
        with self.db() as db:
            for role in ["patient", "doctor", "admin", "other"]:
                user = User(name=role, email=role+"@test.local", role="patient" if role == "other" else role)
                user.set_password("Initial-Test-Password")
                db.add(user)
                db.flush()
                if user.role == "patient":
                    db.add(Patient(user_id=user.id, patient_number=role))
                if role == "doctor":
                    self.doc_user_id = user.id
                    db.add(Doctor(user_id=user.id, staff_number="Staff"))
            db.flush()
            db.add(DoctorPatient(patient_id=1, doctor_id=1))
            db.add(Scan(patient_id=1, original_filename="test.png", storage_key="test.png",
                        sha256="a"*64, status="completed"))
            db.flush()
            db.add(Prediction(scan_id=1, predicted_class="Lung_Nodule", confidence=90,
                              gradcam_storage_key="overlay.jpg", status="completed"))
            db.commit()
        (self.folder / "test.png").write_bytes(b"fixture")

    def enter_patch(self, target):
        target.start()
        self.addCleanup(target.stop)

    def token(self, client, page="/"):
        response = client.get(page)
        self.assertEqual(response.status_code, 200)
        return re.search(rb'name="csrf-token" content="([^"]+)"',response.data)[1].decode()

    def login(self, role, password="Initial-Test-Password"):
        client = portal.app.test_client()
        result = client.post("/login", json={"email":role+"@test.local", "password":password},
                             headers={"X-CSRFToken":self.token(client)})
        self.assertEqual(result.status_code, 200)
        return client

    def post(self, client, path, **fields):
        return client.post(path, data=fields, headers={"X-CSRFToken":self.token(client)})

    def test_patient_result_ownership_and_no_store(self):
        patient=self.login("patient")
        response=patient.get("/result/1")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertNotIn(b"localStorage",response.data)
        other=self.login("other")
        self.assertEqual(other.get("/result/1").status_code,404)
        self.assertEqual(self.post(other,"/result/1/recommendations").status_code,404)
        self.assertEqual(self.login("admin").get("/private/test.png").status_code,404)

    def test_retry_saves_once_without_reclassification(self):
        c=self.login("patient")
        response=Mock()
        response.json.return_value={"response":json.dumps({"summary":"Check images.","recommendations":[str(i) for i in range(5)]})}
        with patch.object(portal.requests,"post",side_effect=[ConnectionError(),response]) as service:
            for _ in range(3):
                self.assertEqual(self.post(c,"/result/1/recommendations").status_code,302)
            self.assertEqual(service.call_count,2)
        with self.db() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(Scan)),1)
            self.assertEqual(db.get(Prediction,1).medgemma_status,"generated")
        self.assertIn(b"Check images.",c.get("/result/1").data)

    def test_legacy_generic_guidance_can_be_regenerated(self):
        c=self.login("patient")
        with self.db() as db:
            prediction=db.get(Prediction,1)
            prediction.medgemma_status="generated"
            prediction.medgemma_summary="Model predicts a lung nodule. Review image for quality and relevance."
            prediction.recommendations=["Check image quality.","Verify the model label."]
            db.commit()
        self.assertIn(b"Generate patient guidance",c.get("/result/1").data)
        response=Mock()
        response.json.return_value={"response":json.dumps({
            "summary":"The classifier flagged a possible nodule in this single image.",
            "recommendations":[f"Discuss result item {i} with your doctor." for i in range(5)],
        })}
        with patch.object(portal.requests,"post",return_value=response):
            self.assertEqual(self.post(c,"/result/1/recommendations").status_code,302)
        with self.db() as db:
            prediction=db.get(Prediction,1)
            self.assertEqual(prediction.medgemma_status,"generated")
            self.assertIn("single image",prediction.medgemma_summary)
            self.assertFalse(portal.medgemma_needs_refresh(prediction))

    def test_password_change_invalidates_both_sessions(self):
        c=self.login("patient")
        second=self.login("patient")
        new="Another-Long-Password"
        self.assertEqual(c.get("/account").status_code,200)
        self.post(c,"/account",current_password="Initial-Test-Password",new_password=new,confirm_password=new)
        for client in (c,second):
            self.assertEqual(client.get("/dashboard").status_code,302)
        self.login("patient",new)
        with self.db() as db:
            self.assertIsNotNone(db.scalar(select(AuditLog).where(AuditLog.action=="password_changed")))

    def test_disable_reenable_and_unassign_revoke_access(self):
        admin=self.login("admin")
        doctor=self.login("doctor")
        self.post(admin,f"/admin/users/{self.doc_user_id}/disable")
        self.assertEqual(doctor.get("/api/doctor/scans").status_code,401)
        self.post(admin,f"/admin/users/{self.doc_user_id}/enable")
        self.assertEqual(doctor.get("/api/doctor/scans").status_code,401)
        doctor=self.login("doctor")
        self.post(admin,"/admin/assignments/1/remove")
        self.assertEqual(doctor.get("/private/test.png").status_code,404)
        self.assertEqual(self.post(doctor,"/doctor/predictions/1/feedback",final_feedback="Test").status_code,404)

    def test_invalid_content_and_analysis_error_leave_no_new_files(self):
        patient=self.login("patient")
        self.assertEqual(self.post(patient,"/predict",file=(BytesIO(b"bad"),"scan.png")).status_code,400)
        stream=BytesIO()
        Image.new("RGB",(24,24)).save(stream,"PNG")
        stream.seek(0)
        with patch.object(portal,"generate_gradcam",side_effect=RuntimeError("simulation")), self.assertLogs(portal.logger,level="ERROR"):
            result=self.post(patient,"/predict",file=(stream,"test.png"))
        self.assertEqual(result.status_code,500)
        self.assertNotIn(b"simulation",result.data)
        self.assertEqual([p.name for p in self.folder.iterdir()],["test.png"])

    def test_missing_time_invalid_json_and_login_limit(self):
        with self.assertRaises(ValueError):
            portal.parse_local_datetime("2035-01-01")
        c=portal.app.test_client()
        headers={"X-CSRFToken":self.token(c)}
        self.assertEqual(c.post("/login",json=["x"],headers=headers).status_code,400)
        for _ in range(8):
            self.assertEqual(c.post("/login",json={"email":"wrong@test.local","password":"bad"},headers=headers).status_code,401)
        self.assertEqual(c.post("/login",json={"email":"wrong@test.local","password":"bad"},headers=headers).status_code,429)

    def test_out_of_scope_medgemma_response_is_not_displayed(self):
        response=Mock()
        response.json.return_value={"response":json.dumps({"summary":"Suggest biopsy.","recommendations":[str(i) for i in range(5)]})}
        with patch.object(portal.requests,"post",return_value=response):
            result=portal.get_medgemma_recommendation("Healthy",99)
        self.assertEqual(result["status"],"unavailable")
        self.assertNotIn("biopsy",result["summary"])
