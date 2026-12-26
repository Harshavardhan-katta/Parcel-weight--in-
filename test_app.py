import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import app


class AppRouteTests(unittest.TestCase):
    def test_root_serves_frontend(self):
        client = TestClient(app)
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Parcel Weigh-In", response.text)

    def test_user_selected_category_is_respected_for_fallbacks(self):
        from app import resolve_material_category

        self.assertEqual(resolve_material_category("heavy_object")["label"], "Heavy object")
        self.assertEqual(resolve_material_category("light_object")["label"], "Light object")
        self.assertEqual(resolve_material_category("empty_object")["label"], "Empty object")
        self.assertEqual(resolve_material_category("cotton")["label"], "Cotton")

    def test_analyze_rejects_request_when_two_photos_fail_measurement(self):
        client = TestClient(app)
        files = []
        base_image = np.random.default_rng(0).integers(0, 256, (320, 320, 3), dtype=np.uint8)
        for side, seed in zip(("front", "left", "right", "back"), range(4)):
            image = np.roll(base_image, shift=seed * 17, axis=0)
            encoded, buffer = cv2.imencode(".png", image)
            self.assertTrue(encoded)
            files.append((side, (f"{side}.png", buffer.tobytes(), "image/png")))

        hashes = []
        for seed in range(4):
            image_hash = np.zeros(256, dtype=bool)
            image_hash[seed * 32:seed * 32 + 16] = True
            hashes.append(image_hash)

        with patch("app.gray_variance", return_value=30.0), \
             patch("app.phash", side_effect=hashes), \
             patch("app.mean_color", return_value=np.array([100.0, 100.0, 100.0])), \
             patch("app.measure_face", side_effect=[
                 ((30.0, 20.0), None),
                 ((30.0, 20.0), None),
                 (None, "reference object not found"),
                 (None, "reference object not found"),
             ]):
            response = client.post("/analyze", data={"category": "cardboard"}, files=files)

        self.assertEqual(response.status_code, 422)
        self.assertFalse(response.json()["ok"])

    def test_check_photo_accepts_good_photo_and_rejects_blank(self):
        client = TestClient(app)
        good = np.full((1200, 900, 3), 120, dtype=np.uint8)
        cv2.rectangle(good, (80, 160), (360, 620), (255, 255, 255), -1)
        cv2.rectangle(good, (520, 200), (840, 820), (60, 60, 60), -1)
        blank = np.full((400, 400, 3), 120, dtype=np.uint8)

        for image, expected in ((good, True), (blank, False)):
            data = cv2.imencode(".png", image)[1].tobytes()
            response = client.post("/check-photo", files={"photo": ("p.png", data, "image/png")})
            self.assertEqual(response.json()["ok"], expected)


if __name__ == "__main__":
    unittest.main()
