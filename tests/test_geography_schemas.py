from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.geography_schemas import (  # noqa: E402
    AdministrativeUnit,
    BoundaryVersion,
    SourceRelease,
    UnitIdentifier,
)
from pydantic import ValidationError  # noqa: E402


class TestGeographySchemas(unittest.TestCase):
    def test_identifiers_preserve_codes_as_strings(self) -> None:
        identifier = UnitIdentifier(
            unit_id="unit-key",
            scheme="LGD",
            value="0012",
            source_release_id="release-1",
        )
        self.assertEqual(identifier.value, "0012")

    def test_ut_is_a_supported_admin_level(self) -> None:
        unit = AdministrativeUnit(unit_id="u", level="ut", name="Example")
        self.assertEqual(unit.level, "ut")

    def test_unverified_or_incomplete_source_metadata_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            SourceRelease(source_id="x", publisher="publisher")

    def test_boundary_requires_source_crs_and_normalized_crs(self) -> None:
        with self.assertRaises(ValidationError):
            BoundaryVersion.model_validate({"unit_id": "u", "source_release_id": "r"})

    def test_invalid_coordinate_range_and_period_are_rejected(self) -> None:
        polygon = {"type": "Polygon", "coordinates": [[[200, 20], [201, 20], [201, 21], [200, 20]]]} 
        with self.assertRaises(ValidationError):
            BoundaryVersion(
                unit_id="u", source_release_id="r", source_crs="EPSG:4326",
                normalized_crs="EPSG:4326", geometry=polygon,
            )
        with self.assertRaises(ValidationError):
            UnitIdentifier(
                unit_id="u", scheme="LGD", value="1", source_release_id="r",
                valid_from="2025-01-02", valid_to="2025-01-01",
            )


if __name__ == "__main__":
    unittest.main()
