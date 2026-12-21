"""Repeatable upload-validation and MedGemma outcome tests."""

import json
import base64
import os
import tempfile
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image
from requests import ConnectionError
from werkzeug.datastructures import FileStorage

import app.main as application


class DayFiveAIUploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_folder = application.app.config["UPLOAD_FOLDER"]
        application.app.config["UPLOAD_FOLDER"] = self.tmp.name

    def tearDown(self):
        application.app.config["UPLOAD_FOLDER"] = self.old_folder
        self.tmp.cleanup()

    def image_file(self, fmt, filename):
        stream = BytesIO()
        Image.new("RGB", (32, 32), "gray").save(stream, format=fmt)
        stream.seek(0)
        return FileStorage(stream=stream, filename=filename)

    def test_accepts_png_and_jpeg_and_rejects_bad_or_spoofed_files(self):
        for fmt, name in (("PNG", "scan.png"), ("JPEG", "scan.jpg"), ("JPEG", "scan.jpeg")):
            path, _url = application.save_uploaded_image(self.image_file(fmt, name))
            self.assertTrue(os.path.isfile(path))
        with self.assertRaises(ValueError):
            application.save_uploaded_image(FileStorage(stream=BytesIO(b"bad"), filename="scan.gif"))
        with self.assertRaises(ValueError):
            application.save_uploaded_image(self.image_file("PNG", "spoof.jpg"))
        self.assertEqual(len(os.listdir(self.tmp.name)), 3)

    def test_medgemma_valid_response(self):
        content = {"summary": "Review the result with a clinician.", "recommendations": [f"Review item {i}" for i in range(5)]}
        response = Mock()
        response.json.return_value = {"response": json.dumps(content)}
        scan_path = os.path.join(self.tmp.name, "scan.jpg")
        with open(scan_path, "wb") as scan:
            scan.write(b"test-image-bytes")
        with patch("app.main.requests.post", return_value=response) as post:
            result = application.get_medgemma_recommendation(
                "Lung_Nodule", 92.0, image_path=scan_path,
                patient_context={"age": 55, "medical_details": "Prior scan noted by patient"},
                prediction_id="test-id",
            )
        self.assertEqual(result["status"], "generated")
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertIn("clinician", result["summary"])
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["images"], [base64.b64encode(b"test-image-bytes").decode("ascii")])
        self.assertIn("55", request["prompt"])
        self.assertIn("Prior scan noted by patient", request["prompt"])
        self.assertIn("classifier flagged a possible lung nodule", request["prompt"])
        self.assertNotIn("Lung_Nodule", request["prompt"])
        self.assertNotIn("You have no scan", request["prompt"])

    def test_no_nodule_prompt_does_not_call_the_patient_healthy(self):
        response = Mock()
        response.json.return_value = {"response": json.dumps({
            "summary": "The classifier did not flag a nodule in this image.",
            "recommendations": [f"Review item {i}" for i in range(5)],
        })}
        with patch("app.main.requests.post", return_value=response) as post:
            result = application.get_medgemma_recommendation("Healthy", 90.0)
        self.assertEqual(result["status"], "generated")
        prompt = post.call_args.kwargs["json"]["prompt"]
        self.assertIn("classifier did not flag a lung nodule", prompt)
        self.assertIn("patient is healthy", prompt)

    def test_unsafe_medgemma_draft_gets_one_corrective_retry(self):
        unsafe = Mock()
        unsafe.json.return_value = {"response": json.dumps({
            "summary": "The classifier did not flag a nodule.",
            "recommendations": [f"Ask about a chest X-ray {i}" for i in range(5)],
        })}
        safe = Mock()
        safe.json.return_value = {"response": json.dumps({
            "summary": "The classifier did not flag a nodule in this single image.",
            "recommendations": [f"Discuss item {i} with your doctor" for i in range(5)],
        })}
        with patch("app.main.requests.post", side_effect=[unsafe, safe]) as post:
            result = application.get_medgemma_recommendation("Healthy", 90.0)
        self.assertEqual(result["status"], "generated")
        self.assertEqual(post.call_count, 2)
        self.assertIn("Your last draft violated the rules", post.call_args_list[1].kwargs["json"]["prompt"])

    def test_followup_imaging_is_only_accepted_as_a_doctor_decision_question(self):
        response = Mock()
        response.json.return_value = {"response": json.dumps({
            "summary": "The classifier result needs review with your doctor.",
            "recommendations": [
                "Ask your doctor whether follow-up imaging is appropriate.",
                "Ask your doctor to explain the classifier result.",
                "Share symptoms that concern you with your doctor.",
                "Review the full scan report with your doctor.",
                "Ask whether older images are available for comparison.",
            ],
        })}
        with patch("app.main.requests.post", return_value=response):
            result = application.get_medgemma_recommendation("Healthy", 90.0)
        self.assertEqual(result["status"], "generated")

    def test_medgemma_unavailable_and_malformed_responses_fall_back_safely(self):
        with patch("app.main.requests.post", side_effect=ConnectionError("offline")):
            unavailable = application.get_medgemma_recommendation("Healthy", 80.0)
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertTrue(unavailable["summary"])
        response = Mock()
        response.json.return_value = {"response": json.dumps({"summary": "Missing suggestions", "recommendations": []})}
        with patch("app.main.requests.post", return_value=response):
            malformed = application.get_medgemma_recommendation("Healthy", 80.0)
        self.assertEqual(malformed["status"], "unavailable")
        self.assertTrue(malformed["recommendations"])


if __name__ == "__main__":
    unittest.main()
