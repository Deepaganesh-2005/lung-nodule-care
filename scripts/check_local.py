"""End-to-end test using a fresh temporary PostgreSQL cluster and real local MedGemma."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from threading import Thread
from time import monotonic

from PIL import Image
import requests
from sqlalchemy import select
from waitress import create_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = "http://127.0.0.1:5081"
PASSWORD = secrets.token_urlsafe(20)


def request(client, path, expected=200, **kw):
    method = "POST" if kw else "GET"
    response = client.request(method, BASE + path, timeout=220, allow_redirects=False, **kw)
    if response.status_code != expected:
        raise AssertionError(f"{method} {path} gave {response.status_code}, expected {expected}")
    return response


def login(role):
    client = requests.Session()
    client.trust_env = False
    def refresh(path):
        token = re.search('name="csrf-token" content="([^"]+)"', request(client,path).text)[1]
        client.headers["X-CSRFToken"] = token
    refresh("/")
    body = {"email": role + "@portal.test", "password": PASSWORD}
    if role == "patient":
        request(client, "/register", json=dict(body, name="Demo Patient", age=43))
    request(client, "/login", json=body)
    refresh({"admin":"/admin/dashboard", "doctor":"/doctor/dashboard", "patient":"/dashboard"}[role])
    return client


def exercise(db, fixtures):
    from app.models import Appointment, Doctor, Patient, Prediction
    admin = login("admin")
    patient = login("patient")
    request(admin, "/admin/doctors", 302, data={"email":"doctor@portal.test", "name":"Demo Doctor",
            "password":PASSWORD, "specialty":"Pulmonology"})
    with db() as session:
        doc = session.scalar(select(Doctor))
        pid = session.scalar(select(Patient.id))
        assert doc.approval_status == "Pending Approval"
    request(admin, f"/admin/doctors/{doc.id}/approve", 302, data={})
    request(admin, "/admin/assignments", 302, data={"doctor_id":doc.id, "patient_id":pid})
    doctor = login("doctor")
    request(patient, "/admin/dashboard", 403)
    request(doctor, "/api/patient/scans", 403)
    request(patient, "/predict", 400, files={"file":("broken.jpg",b"not a jpeg")})
    request(patient, "/patient/profile", 302, data={"age":43, "medical_details":"Sample record for review"})
    print("Registration, login, approval, assignment, role checks and invalid upload passed.", flush=True)
    generated = []
    for label, filename in [("Lung_Nodule","nodule_00001.png"),("Healthy","healthy_00001.png")]:
        start = monotonic()
        image = fixtures / label / filename
        with image.open("rb") as stream:
            result = request(patient, "/predict", files={"file":(filename,stream)}).json()
        rid = result["database_prediction_id"]
        page = request(patient, result["result_url"]).text
        assert "Grad-CAM overlay" in page and "qualified doctor" in page
        assert result["confidence"] in page and 0 <= float(result["confidence"].rstrip("%")) <= 100
        for key in ("original_image", "gradcam_image"):
            content = request(patient,result[key])
            assert "no-store" in content.headers["Cache-Control"]
            with Image.open(BytesIO(content.content)) as read:
                read.load()
                with Image.open(image) as source:
                    assert read.size == source.size
            request(doctor,result[key])
            request(admin,result[key],404)
        with db() as session:
            row = session.get(Prediction, rid)
            assert row.scan.patient_id == pid and row.model_sha256
            assert row.medgemma_summary == result["medgemma_summary"] and row.recommendations == result["recommendations"]
            assert row.predicted_class == label, (label,row.predicted_class)
        print(filename,result["prediction"],result["confidence"],"Grad-CAM decoded, MedGemma",
              result["medgemma_status"],len(result["recommendations"]),"items,",round(monotonic()-start,1),"s",flush=True)
        if result["medgemma_status"] == "generated":
            assert len(result["recommendations"]) == 5
            generated.append(label)
        request(doctor, f"/doctor/predictions/{rid}/feedback", 302, data={
            "clinical_comments":"Image received", "final_feedback":"Sample review complete"})
        assert "Sample review complete" in request(patient, result["result_url"]).text
    assert len(request(patient,"/api/patient/scans").json()["scans"]) == 2
    future = datetime.now(timezone.utc) + timedelta(days=10)
    for n, outcome in enumerate(["Completed","Rejected","Cancelled","Pending"]):
        date = (future + timedelta(days=n)).strftime("%Y-%m-%dT%H:%M")
        request(patient, "/appointments", 302, data={"doctor_id":doc.id, "starts_at":date,"reason":"Review scan"})
        with db() as session:
            aid = session.scalar(select(Appointment.id).order_by(Appointment.id.desc()))
        manage = f"/doctor/appointments/{aid}/action"
        if outcome == "Completed":
            request(doctor,manage,302,data={"action":"approve"})
            request(doctor,manage,302,data={"action":"reschedule","new_datetime":(future+timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M"),"reschedule_reason":"Schedule change"})
            assert "Confirm proposed time" in request(patient,"/dashboard").text
            request(patient,f"/appointments/{aid}/confirm-reschedule",302,data={})
            request(doctor,manage,302,data={"action":"complete"})
        if outcome == "Rejected":
            request(doctor,manage,302,data={"action":"reject"})
        if outcome == "Cancelled":
            request(patient,f"/appointments/{aid}/cancel",302,data={})
        with db() as session:
            assert session.get(Appointment,aid).status == outcome
    for c in (patient,admin,doctor):
        request(c, "/logout", 302, data={"return_home":"1"})
        request(c,"/dashboard",302)
    print("Feedback, appointment lifecycle, scan history and form logout passed.",flush=True)
    if len(generated) != 2:
        raise AssertionError("Live MedGemma did not generate both checklists. Check Ollama.")


def main():
    fixtures = ROOT / "Lung_CT_Class_Dataset" / "Lung_CT_Class_Dataset"
    if not fixtures.exists():
        fixtures = ROOT / "tests" / "fixtures"
    with tempfile.TemporaryDirectory(prefix="portal-check-") as directory:
        os.environ.update(LUNG_INSTANCE=directory, LUNG_PG_PORT="55433", FLASK_SECRET_KEY=secrets.token_hex(32))
        from app.local_db import start, stop
        start()
        try:
            from app.db import SessionLocal, engine, initialize_database
            from app.models import User
            initialize_database()
            with SessionLocal() as session:
                admin = User(email="admin@portal.test", role="admin", name="Demo Admin")
                admin.set_password(PASSWORD)
                session.add(admin)
                session.commit()
            from app.main import app
            server = create_server(app, host="127.0.0.1",port=5081,channel_timeout=300)
            worker = Thread(target=server.run,daemon=True)
            worker.start()
            try:
                exercise(SessionLocal, fixtures)
                if "--inspect" in sys.argv:
                    print("Temporary UI check at",BASE,"use [role]@portal.test with",PASSWORD,flush=True)
                    input("Press Enter when finished. ")
            finally:
                server.close()
                server.task_dispatcher.shutdown()
                engine.dispose()
        finally:
            stop()


if __name__ == "__main__":
    main()
