import unittest

import cv2
import numpy as np

from app import find_reference_contour, measure_face


class MeasurementDetectionTests(unittest.TestCase):
    def test_reference_detection_rejects_object_outline_without_a4_sheet(self):
        img = np.full((800, 800, 3), 218, dtype=np.uint8)
        cv2.rectangle(img, (250, 180), (570, 620), (40, 40, 40), -1)

        self.assertIsNone(find_reference_contour(img))

    def test_measure_face_finds_reference_and_parcel(self):
        img = np.full((1200, 900, 3), 120, dtype=np.uint8)
        cv2.rectangle(img, (80, 160), (360, 620), (255, 255, 255), -1)
        cv2.rectangle(img, (520, 200), (940, 820), (60, 60, 60), -1)

        result, error = measure_face(img, 21.0, 29.7)

        self.assertIsNone(error)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 2)
        self.assertGreater(result[0], 0)
        self.assertGreater(result[1], 0)


if __name__ == "__main__":
    unittest.main()
