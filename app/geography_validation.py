"""Manifest and identity checks for provenance-gated geography imports.

These checks validate source metadata and test fixtures only. They do not load
or publish any of the partial Survey of India data acquired for Phase 4B.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geography_schemas import AdministrativeUnit, UnitIdentifier


class GeographyDatasetEntry(BaseModel):
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    dataset_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    validation_status: Literal["verified", "partially_verified", "unverified", "unavailable"]
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    source_size_bytes: int | None = Field(default=None, ge=1)
    http_status: int | None = None

    @model_validator(mode="after")
    def downloaded_source_has_integrity_record(self):
        if self.http_status == 200 and (self.source_sha256 is None or self.source_size_bytes is None):
            raise ValueError("HTTP 200 source requires its actual file size and SHA-256")
        return self


class GeographyManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    manifest_version: int = Field(ge=1)
    verification_date: date
    datasets: list[GeographyDatasetEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def dataset_ids_are_unique(self):
        ids = [dataset.dataset_id for dataset in self.datasets]
        if len(ids) != len(set(ids)):
            raise ValueError("dataset_id values must be unique")
        return self


class DistrictIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    feature_id: str = Field(min_length=1)
    district_name: str | None = None
    state_code: str | None = None
    district_code: str | None = None
    reconciliation_status: Literal[
        "matched_to_lgd", "missing_identifier", "unmatched_boundary",
        "unmatched_lgd", "duplicate_candidate", "unresolved", "state_mismatch", "name_mismatch",
    ]

    @model_validator(mode="after")
    def match_requires_both_codes(self):
        if self.reconciliation_status == "matched_to_lgd" and not (self.state_code and self.district_code):
            raise ValueError("a matched record requires both state and district identifiers")
        if self.reconciliation_status == "missing_identifier" and self.state_code and self.district_code:
            raise ValueError("missing_identifier status requires at least one missing code")
        return self


class GeographyValidationError(ValueError):
    pass


class ReconciliationRecord(BaseModel):
    feature_id: str
    state_code: str | None
    district_code: str | None
    status: Literal[
        "matched_to_lgd", "missing_identifier", "unmatched_boundary",
        "duplicate_candidate", "state_mismatch", "name_mismatch",
    ]
    potential_name_change: bool = False


class ReconciliationSummary(BaseModel):
    records: list[ReconciliationRecord]
    counts: dict[str, int]
    unmatched_lgd_keys: list[tuple[str, str]]
    invalid_lgd_rows: list[str]
    duplicate_lgd_keys: list[tuple[str, str]]


class ForensicReconciliationRecord(BaseModel):
    """Audit classification retaining the source identifiers verbatim."""

    feature_id: str
    source_state_code: str | None
    source_district_code: str | None
    status: Literal[
        "EXACT_IDENTIFIER_AND_NAME_MATCH",
        "IDENTIFIER_MATCH_NAME_CONFLICT",
        "NAME_MATCH_IDENTIFIER_CONFLICT",
        "STATE_CONFLICT",
        "UNMATCHED",
        "UNUSABLE_IDENTIFIER",
        "AMBIGUOUS",
    ]
    candidate_row_ids: list[str] = Field(default_factory=list)


def reconcile_forensic_records(
    boundaries: Iterable[Mapping[str, object]],
    directory_rows: Iterable[Mapping[str, object]],
) -> list[ForensicReconciliationRecord]:
    """Classify code/name evidence without rewriting source identifiers.

    Numeric code normalization is used only to compare zero-padded serializations;
    the returned fields preserve the exact source strings. Name-only candidates
    are explicitly labeled and never promoted to identifier matches.
    """
    directory = list(directory_rows)
    by_pair: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    by_district: dict[str, list[Mapping[str, object]]] = {}
    by_name: dict[str, list[Mapping[str, object]]] = {}
    for index, row in enumerate(directory):
        state, district = _code(row.get("state_code")), _code(row.get("district_code"))
        if state is not None and district is not None:
            by_pair.setdefault((state, district), []).append(row)
            by_district.setdefault(district, []).append(row)
        name = _name(row.get("district_name"))
        if name:
            by_name.setdefault(name, []).append(row)

    results: list[ForensicReconciliationRecord] = []
    for index, row in enumerate(boundaries):
        raw_state = str(row.get("state_code")).strip() if row.get("state_code") is not None else ""
        raw_district = str(row.get("district_code")).strip() if row.get("district_code") is not None else ""
        state, district = _code(raw_state), _code(raw_district)
        feature_id = str(row.get("feature_id", index))
        name = _name(row.get("district_name"))
        candidates: list[Mapping[str, object]] = []

        if state is None or district is None:
            status = "UNUSABLE_IDENTIFIER"
        elif len(by_pair.get((state, district), [])) > 1:
            status = "AMBIGUOUS"
            candidates = by_pair[(state, district)]
        elif (pair := by_pair.get((state, district))):
            candidates = pair
            status = (
                "EXACT_IDENTIFIER_AND_NAME_MATCH"
                if name and name == _name(pair[0].get("district_name"))
                else "IDENTIFIER_MATCH_NAME_CONFLICT"
            )
        elif len(by_name.get(name, [])) > 1:
            status = "AMBIGUOUS"
            candidates = by_name[name]
        elif name and by_name.get(name):
            candidates = by_name[name]
            status = "NAME_MATCH_IDENTIFIER_CONFLICT"
        elif by_district.get(district):
            candidates = by_district[district]
            status = "STATE_CONFLICT"
        else:
            status = "UNMATCHED"

        results.append(ForensicReconciliationRecord(
            feature_id=feature_id,
            source_state_code=raw_state or None,
            source_district_code=raw_district or None,
            status=status,
            candidate_row_ids=[str(candidate.get("row_id", "")) for candidate in candidates],
        ))
    return results


def _code(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    # Comparison-only numeric key. This does not establish shared code semantics.
    return str(int(text)) if text and text.isascii() and text.isdigit() else None


def _name(value: object) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", str(value or "").casefold(), flags=re.UNICODE).split())


def validate_lgd_directory(rows: Iterable[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Validate one LGD district snapshot before reconciliation or import."""
    validated = list(rows)
    seen_pairs: set[tuple[str, str]] = set()
    seen_district_codes: set[str] = set()
    state_names: dict[str, str] = {}
    for index, row in enumerate(validated):
        state = _code(row.get("state_code"))
        district = _code(row.get("district_code"))
        if state is None or district is None or not _name(row.get("state_name")) or not _name(row.get("district_name")):
            raise GeographyValidationError(f"LGD row {row.get('row_id', index)!r} has missing or invalid code/name fields")
        pair = (state, district)
        if pair in seen_pairs:
            raise GeographyValidationError(f"duplicate LGD state/district code pair {pair!r}")
        if district in seen_district_codes:
            raise GeographyValidationError(f"duplicate LGD district identifier {district!r}")
        seen_pairs.add(pair)
        seen_district_codes.add(district)
        name = _name(row.get("state_name"))
        prior = state_names.setdefault(state, name)
        if prior != name:
            raise GeographyValidationError(f"state code {state!r} maps to multiple state names")
    return validated


def reconcile_boundary_codes(
    boundaries: Iterable[Mapping[str, object]], lgd_rows: Iterable[Mapping[str, object]],
) -> ReconciliationSummary:
    """Legacy normalized-code comparison; use reconcile_forensic_records for audit.

    This function normalizes zero padding and should only be interpreted as a
    candidate comparison, not proof that the source fields use the same code
    system. Names never create a code match.
    """
    boundaries = list(boundaries)
    lgd_rows = list(lgd_rows)
    lgd_by_key: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    invalid_lgd_rows: list[str] = []
    state_names: dict[str, set[str]] = {}

    for index, row in enumerate(lgd_rows):
        state = _code(row.get("state_code"))
        district = _code(row.get("district_code"))
        row_id = str(row.get("row_id", index))
        if state is None or district is None:
            invalid_lgd_rows.append(row_id)
            continue
        lgd_by_key.setdefault((state, district), []).append(row)
        if _name(row.get("state_name")):
            state_names.setdefault(state, set()).add(_name(row.get("state_name")))

    inconsistent_states = {code for code, names in state_names.items() if len(names) > 1}
    duplicate_lgd = {key for key, values in lgd_by_key.items() if len(values) > 1}
    boundary_keys: Counter[tuple[str, str]] = Counter()
    boundary_values: list[tuple[str, str, str, str, str]] = []
    for index, row in enumerate(boundaries):
        state, district = _code(row.get("state_code")), _code(row.get("district_code"))
        feature_id = str(row.get("feature_id", index))
        if state and district:
            boundary_keys[(state, district)] += 1
        boundary_values.append((feature_id, state or "", district or "", _name(row.get("state_name")), _name(row.get("district_name"))))

    records: list[ReconciliationRecord] = []
    matched_lgd: set[tuple[str, str]] = set()
    for feature_id, state, district, state_name, district_name in boundary_values:
        if not state or not district:
            status = "missing_identifier"
            potential_name_change = False
        else:
            key = (state, district)
            candidates = lgd_by_key.get(key, [])
            if boundary_keys[key] > 1 or key in duplicate_lgd:
                status, potential_name_change = "duplicate_candidate", False
            elif key in lgd_by_key and state in inconsistent_states:
                status, potential_name_change = "state_mismatch", False
            elif candidates:
                lgd = candidates[0]
                if state_name and _name(lgd.get("state_name")) and state_name != _name(lgd.get("state_name")):
                    status, potential_name_change = "state_mismatch", False
                elif district_name and _name(lgd.get("district_name")) and district_name != _name(lgd.get("district_name")):
                    status, potential_name_change = "name_mismatch", True
                    matched_lgd.add(key)
                else:
                    status, potential_name_change = "matched_to_lgd", False
                    matched_lgd.add(key)
            elif any(candidate_district == district for _, candidate_district in lgd_by_key):
                status, potential_name_change = "state_mismatch", False
            else:
                status, potential_name_change = "unmatched_boundary", False
        records.append(ReconciliationRecord(
            feature_id=feature_id, state_code=state or None, district_code=district or None,
            status=status, potential_name_change=potential_name_change,
        ))

    counts = dict(Counter(record.status for record in records))
    unmatched_lgd = sorted(set(lgd_by_key) - matched_lgd)
    return ReconciliationSummary(
        records=records, counts=counts, unmatched_lgd_keys=unmatched_lgd,
        invalid_lgd_rows=invalid_lgd_rows, duplicate_lgd_keys=sorted(duplicate_lgd),
    )


def compare_crs_definitions(prj: Mapping[str, object], declared: Mapping[str, object]) -> dict[str, object]:
    """Compare parsed CRS metadata without assigning/overriding an authority code."""
    keys = ("projection", "datum", "axis_order", "linear_unit")
    structural_matches = all(prj.get(key) == declared.get(key) for key in keys)
    prj_params = prj.get("parameters", {})
    declared_params = declared.get("parameters", {})
    if not isinstance(prj_params, Mapping) or not isinstance(declared_params, Mapping):
        raise GeographyValidationError("CRS parameters must be mapping objects")
    parameter_differences = {
        key: {"prj": float(prj_params[key]), "declared": float(declared_params[key])}
        for key in set(prj_params) & set(declared_params)
        if float(prj_params[key]) != float(declared_params[key])
    }
    missing_parameters = sorted(set(prj_params) ^ set(declared_params))
    return {
        "structural_matches": structural_matches,
        "exact_parameter_match": not parameter_differences and not missing_parameters,
        "parameter_differences": parameter_differences,
        "missing_parameters": missing_parameters,
        "authority_override_performed": False,
    }


class LicenseAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_urls: list[str] = Field(min_length=1)
    package_constraint: str = Field(min_length=1)
    policy_context: str = Field(min_length=1)
    status: Literal["unresolved", "confirmed_permitted", "confirmed_restricted"]
    academic_research: Literal["unresolved", "permitted", "restricted"]
    hackathon_demonstration: Literal["unresolved", "permitted", "restricted"]
    modification_reprojection: Literal["unresolved", "permitted", "restricted"]
    application_storage: Literal["unresolved", "permitted", "restricted"]
    public_web_deployment: Literal["unresolved", "permitted", "restricted"]
    derived_file_redistribution: Literal["unresolved", "permitted", "restricted"]
    clarification_authority: str = Field(min_length=1)

    @model_validator(mode="after")
    def uncertain_rights_must_not_be_marked_permitted(self):
        uses = (self.academic_research, self.hackathon_demonstration, self.modification_reprojection,
                self.application_storage, self.public_web_deployment, self.derived_file_redistribution)
        if self.status == "unresolved" and "permitted" in uses:
            raise ValueError("unresolved package rights cannot assert a permitted use")
        return self


def validate_district_identities(records: Iterable[DistrictIdentity | Mapping[str, object]]) -> list[DistrictIdentity]:
    """Reject duplicate claimed LGD keys; preserve all explicitly unresolved rows."""
    validated = [record if isinstance(record, DistrictIdentity) else DistrictIdentity.model_validate(record) for record in records]
    seen: dict[tuple[str, str], str] = {}
    for record in validated:
        if record.reconciliation_status != "matched_to_lgd":
            continue
        key = (record.state_code or "", record.district_code or "")
        if key in seen:
            raise GeographyValidationError(
                f"duplicate matched state/district identifier {key!r}: {seen[key]} and {record.feature_id}"
            )
        seen[key] = record.feature_id
    return validated


def validate_admin_hierarchy(units: Iterable[AdministrativeUnit]) -> None:
    rows = list(units)
    by_id = {unit.unit_id: unit for unit in rows}
    if len(by_id) != len(rows):
        raise GeographyValidationError("administrative unit IDs must be unique")
    expected_parent = {"district": {"state", "ut"}, "subdistrict": {"district"}, "village": {"subdistrict"}}
    for unit in rows:
        if unit.parent_unit_id is None:
            continue
        parent = by_id.get(unit.parent_unit_id)
        if parent is None:
            raise GeographyValidationError(f"parent unit {unit.parent_unit_id!r} for {unit.unit_id!r} is absent")
        allowed = expected_parent.get(unit.level)
        if allowed is not None and parent.level not in allowed:
            raise GeographyValidationError(
                f"{unit.level} unit {unit.unit_id!r} must have parent level in {sorted(allowed)}"
            )


def validate_unique_identifiers(identifiers: Iterable[UnitIdentifier]) -> None:
    seen: dict[tuple[str, str, str], str] = {}
    for item in identifiers:
        key = (item.scheme, item.value, item.source_release_id)
        prior = seen.get(key)
        if prior is not None and prior != item.unit_id:
            raise GeographyValidationError(f"identifier {key!r} assigned to multiple units: {prior!r}, {item.unit_id!r}")
        seen[key] = item.unit_id
