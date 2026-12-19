from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.geography_schemas import AdministrativeUnit, BoundaryGeometry, UnitIdentifier  # noqa: E402
from app.geography_validation import (  # noqa: E402
    DistrictIdentity,
    GeographyDatasetEntry,
    GeographyManifest,
    GeographyValidationError,
    LicenseAssessment,
    compare_crs_definitions,
    reconcile_boundary_codes,
    reconcile_forensic_records,
    validate_admin_hierarchy,
    validate_district_identities,
    validate_lgd_directory,
    validate_unique_identifiers,
)
from app.main import create_app  # noqa: E402


class TestSyntheticGeographyFixtures(unittest.TestCase):
    """Synthetic records are isolated validation fixtures; none are served."""

    def test_actual_manifest_metadata_and_checksum_fields_validate(self):
        manifest_path = BACKEND / "data" / "geography" / "manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = GeographyManifest.model_validate(document)
        self.assertEqual(len(manifest.datasets), 2)
        soi = next(row for row in manifest.datasets if row.dataset_id.startswith("soi_"))
        self.assertEqual(soi.validation_status, "partially_verified")
        self.assertEqual(len(soi.source_sha256), 64)
        lgd = next(row for row in manifest.datasets if row.dataset_id.startswith("lgd_"))
        self.assertEqual(lgd.validation_status, "partially_verified")
        self.assertEqual(len(lgd.source_sha256), 64)
        self.assertEqual(document["datasets"][1]["district_count"], 790)
        self.assertEqual(document["datasets"][1]["reconciliation"]["exact_code_pairs"], 183)

    def test_manifest_rejects_duplicate_ids_and_missing_integrity(self):
        base = {"dataset_id": "d", "publisher": "official publisher", "validation_status": "verified"}
        with self.assertRaises(ValidationError):
            GeographyManifest(manifest_version=1, verification_date="2026-12-17", datasets=[base, base])
        with self.assertRaises(ValidationError):
            GeographyDatasetEntry(**{**base, "http_status": 200})

    def test_duplicate_and_missing_district_identifiers_are_explicit(self):
        missing = DistrictIdentity(
            feature_id="unresolved-1", district_name=None, state_code=None,
            district_code=None, reconciliation_status="missing_identifier",
        )
        valid = DistrictIdentity(
            feature_id="boundary-1", district_name="Example", state_code="01",
            district_code="002", reconciliation_status="matched_to_lgd",
        )
        self.assertEqual(len(validate_district_identities([missing, valid])), 2)
        with self.assertRaises(GeographyValidationError):
            validate_district_identities([valid, valid.model_copy(update={"feature_id": "boundary-2"})])
        with self.assertRaises(ValidationError):
            DistrictIdentity(feature_id="bad", reconciliation_status="matched_to_lgd")

    def test_hierarchy_and_identifier_uniqueness(self):
        state = AdministrativeUnit(unit_id="s", level="state", name="Fixture State")
        district = AdministrativeUnit(unit_id="d", level="district", name="Fixture District", parent_unit_id="s")
        validate_admin_hierarchy([state, district])
        with self.assertRaises(GeographyValidationError):
            validate_admin_hierarchy([district])
        with self.assertRaises(GeographyValidationError):
            validate_admin_hierarchy([state, district.model_copy(update={"parent_unit_id": "d"})])
        ids = [
            UnitIdentifier(unit_id="d1", scheme="LGD", value="002", source_release_id="r"),
            UnitIdentifier(unit_id="d2", scheme="LGD", value="002", source_release_id="r"),
        ]
        with self.assertRaises(GeographyValidationError):
            validate_unique_identifiers(ids)

    def test_geography_api_stays_unavailable_without_reconciled_dataset(self):
        client = TestClient(create_app())
        response = client.get("/api/v1/geography/districts")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["code"], "not_implemented")
        health = client.get("/api/v1/health").json()
        self.assertFalse(health["capabilities"]["geography"]["implemented"])

    def test_lgd_unique_codes_relationships_and_reconciliation_classifications(self):
        lgd = [
            {"row_id": "l1", "state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"},
            {"row_id": "l2", "state_code": "01", "state_name": "Alpha", "district_code": "002", "district_name": "Two"},
            {"row_id": "bad", "state_code": "01", "state_name": "Alpha", "district_code": "bad", "district_name": "Invalid"},
        ]
        boundaries = [
            {"feature_id": "exact", "state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"},
            {"feature_id": "name-diff", "state_code": "01", "state_name": "Alpha", "district_code": "002", "district_name": "Old Two"},
            {"feature_id": "wrong-state", "state_code": "02", "state_name": "Beta", "district_code": "001", "district_name": "One"},
            {"feature_id": "unmatched", "state_code": "03", "state_name": "Gamma", "district_code": "999", "district_name": "Unknown"},
            {"feature_id": "missing", "state_code": "", "district_code": "", "district_name": "Disputed"},
        ]
        report = reconcile_boundary_codes(boundaries, lgd)
        self.assertEqual([r.status for r in report.records], [
            "matched_to_lgd", "name_mismatch", "state_mismatch", "unmatched_boundary", "missing_identifier",
        ])
        self.assertTrue(report.records[1].potential_name_change)
        self.assertEqual(report.unmatched_lgd_keys, [])
        self.assertEqual(report.invalid_lgd_rows, ["bad"])
        self.assertEqual(validate_lgd_directory(lgd[:2]), lgd[:2])
        with self.assertRaises(GeographyValidationError):
            validate_lgd_directory([lgd[0], {**lgd[1], "district_code": "1"}])

    def test_lgd_code_zero_padding_is_serialization_not_identifier_difference(self):
        report = reconcile_boundary_codes(
            [{"feature_id": "b", "state_code": "01", "district_code": "001", "state_name": "Alpha", "district_name": "One"}],
            [{"row_id": "l", "state_code": "1", "district_code": "1", "state_name": "Alpha", "district_name": "One"}],
        )
        self.assertEqual(report.records[0].status, "matched_to_lgd")
        self.assertEqual(report.records[0].state_code, "1")
        self.assertEqual(report.records[0].district_code, "1")

    def test_forensic_reconciliation_keeps_raw_codes_and_separates_name_candidates(self):
        directory = [
            {"row_id": "a", "state_code": "1", "state_name": "Alpha", "district_code": "1", "district_name": "One"},
            {"row_id": "b", "state_code": "1", "state_name": "Alpha", "district_code": "2", "district_name": "Two"},
            {"row_id": "c", "state_code": "2", "state_name": "Beta", "district_code": "3", "district_name": "Three"},
            {"row_id": "d", "state_code": "2", "state_name": "Beta", "district_code": "4", "district_name": "Twin"},
            {"row_id": "e", "state_code": "2", "state_name": "Beta", "district_code": "5", "district_name": "Twin"},
        ]
        boundaries = [
            {"feature_id": "exact", "state_code": "01", "district_code": "001", "district_name": "One"},
            {"feature_id": "name_conflict", "state_code": "1", "district_code": "2", "district_name": "Old Two"},
            {"feature_id": "name_only", "state_code": "9", "district_code": "9", "district_name": "Three"},
            {"feature_id": "state_conflict", "state_code": "9", "district_code": "3", "district_name": "Elsewhere"},
            {"feature_id": "unmatched", "state_code": "9", "district_code": "99", "district_name": "Absent"},
            {"feature_id": "unusable", "state_code": "", "district_code": "NOT AVAILABLE", "district_name": "Unknown"},
            {"feature_id": "ambiguous", "state_code": "9", "district_code": "8", "district_name": "Twin"},
        ]
        result = reconcile_forensic_records(boundaries, directory)
        self.assertEqual([record.status for record in result], [
            "EXACT_IDENTIFIER_AND_NAME_MATCH", "IDENTIFIER_MATCH_NAME_CONFLICT",
            "NAME_MATCH_IDENTIFIER_CONFLICT", "STATE_CONFLICT", "UNMATCHED",
            "UNUSABLE_IDENTIFIER", "AMBIGUOUS",
        ])
        self.assertEqual(result[0].source_state_code, "01")
        self.assertEqual(result[0].source_district_code, "001")
        self.assertEqual(result[2].candidate_row_ids, ["c"])
        self.assertEqual(result[6].candidate_row_ids, ["d", "e"])

    def test_reconciliation_rejects_duplicate_lgd_and_boundary_candidates(self):
        lgd = [
            {"state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"},
            {"state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"},
        ]
        boundaries = [
            {"feature_id": "b1", "state_code": "01", "district_code": "001"},
            {"feature_id": "b2", "state_code": "01", "district_code": "001"},
        ]
        report = reconcile_boundary_codes(boundaries, lgd)
        self.assertEqual(report.counts["duplicate_candidate"], 2)
        self.assertEqual(report.duplicate_lgd_keys, [("1", "1")])

    def test_conflicting_state_names_in_lgd_are_not_reconciled(self):
        lgd = [
            {"state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"},
            {"state_code": "01", "state_name": "Other Alpha", "district_code": "002", "district_name": "Two"},
        ]
        boundary = [{"feature_id": "b1", "state_code": "01", "state_name": "Alpha", "district_code": "001", "district_name": "One"}]
        self.assertEqual(reconcile_boundary_codes(boundary, lgd).records[0].status, "state_mismatch")

    def test_crs_comparison_checks_projection_axes_units_and_exact_parameters(self):
        prj = {
            "projection": "Lambert Conformal Conic 2SP", "datum": "WGS84",
            "axis_order": ["Easting", "Northing"], "linear_unit": "metre",
            "parameters": {"latitude_of_origin": 24, "central_meridian": 80,
                           "standard_parallel_1": 12.472944, "standard_parallel_2": 35.172806,
                           "false_easting": 4000000, "false_northing": 4000000},
        }
        epsg = {**prj, "parameters": {**prj["parameters"], "standard_parallel_1": 12.472955,
                                       "standard_parallel_2": 35.1728044444444}}
        result = compare_crs_definitions(prj, epsg)
        self.assertTrue(result["structural_matches"])
        self.assertFalse(result["exact_parameter_match"])
        self.assertIn("standard_parallel_1", result["parameter_differences"])
        self.assertFalse(result["authority_override_performed"])

    def test_invalid_geometry_and_license_provenance_are_rejected_or_explicit(self):
        with self.assertRaises(ValidationError):
            BoundaryGeometry(type="Polygon", coordinates=[[[0, 0], [1, 0], [1, 1], [0, 1]]])
        manifest = json.loads((BACKEND / "data" / "geography" / "manifest.json").read_text(encoding="utf-8"))
        assessment = LicenseAssessment.model_validate(manifest["license_assessment"])
        self.assertEqual(assessment.status, "unresolved")
        self.assertEqual(assessment.public_web_deployment, "unresolved")
        with self.assertRaises(ValidationError):
            LicenseAssessment(**{
                **assessment.model_dump(), "public_web_deployment": "permitted",
            })


if __name__ == "__main__":
    unittest.main()
