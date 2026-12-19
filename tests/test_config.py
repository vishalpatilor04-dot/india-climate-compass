from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings  # noqa: E402


class TestSettings(unittest.TestCase):
    def test_environment_settings_are_parsed_and_timeout_is_validated(self) -> None:
        with patch.dict("os.environ", {
            "VCC_APP_ENV": "test",
            "VCC_CACHE_DIR": "./test-cache",
            "VCC_CORS_ORIGINS": "http://localhost:5500, https://example.test",
            "VCC_UPSTREAM_TIMEOUT_SECONDS": "12.5",
        }, clear=True):
            settings = Settings.from_environment()

        self.assertEqual(settings.app_environment, "test")
        self.assertEqual(settings.cache_dir, Path("./test-cache"))
        self.assertEqual(settings.allowed_cors_origins, ("http://localhost:5500", "https://example.test"))
        self.assertEqual(settings.upstream_timeout_seconds, 12.5)

        with patch.dict("os.environ", {"VCC_UPSTREAM_TIMEOUT_SECONDS": "0"}, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_environment()


if __name__ == "__main__":
    unittest.main()
