import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


class SoilMoistureCapabilityTests(unittest.TestCase):
    def test_health_reports_unavailable_without_verified_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            client = TestClient(create_app(cache_dir=Path(temporary)))
            response = client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        capability = response.json()["capabilities"]["soil_moisture"]
        self.assertFalse(capability["implemented"])
        self.assertFalse(capability["available"])
        self.assertEqual(capability["status"], "unavailable_no_verified_source_data")
        self.assertIn("No inspected", capability["message"])

    def test_no_point_data_route_is_registered(self):
        with tempfile.TemporaryDirectory() as temporary:
            response = TestClient(create_app(cache_dir=Path(temporary))).get(
                "/api/climate/soil-moisture/point?lat=21.1&lon=79.0"
            )
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
