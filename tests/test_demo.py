"""Smoke tests using a synthetic crop. No webcam or private data is needed."""

import json
import math
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from camera_app import Handler, LABELS, ThreadingHTTPServer  # noqa: E402


class DemoSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, path, data=None, headers=None):
        req = Request(self.base + path, data=data, headers=headers or {})
        with urlopen(req, timeout=10) as response:
            return response.read()

    def test_camera_page_and_four_animation_routes(self):
        self.assertIn(b"Ifoda animatsiyasi", self.request("/"))
        for label in ("happy", "neutral", "angry", "sad"):
            with self.subTest(label=label):
                gif = self.request(f"/expression-gif/{label}.gif")
                self.assertIn(gif[:6], {b"GIF87a", b"GIF89a"})
                still = self.request(f"/expression-gif/{label}.png")
                self.assertTrue(still.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_checkpoint_loads_without_private_data(self):
        status = json.loads(self.request("/api/status"))
        self.assertTrue(status["model_ready"], status["model_error"])
        self.assertEqual(status["training_run"], "full90")
        self.assertEqual(status["model_info"]["parameters"], 130_556)
        self.assertEqual(status["model_info"]["selected_epoch"], 46)

    def test_prediction_contains_four_finite_scores(self):
        crop = bytes(range(256)) * 4
        result = json.loads(self.request("/api/predict", crop, {"X-Prediction-View": "scores"}))
        scores = result["scores"]
        self.assertEqual(tuple(scores), LABELS)
        self.assertTrue(all(math.isfinite(value) and 0 <= value <= 1 for value in scores.values()))
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)

    def test_malformed_crop_is_rejected(self):
        with self.assertRaises(HTTPError) as caught:
            self.request("/api/predict", b"\x00")
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()


if __name__ == "__main__":
    unittest.main()
