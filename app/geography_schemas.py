"""Validation contracts for provenance-aware administrative geography.

These models intentionally define no built-in boundaries or identifiers. An
import must provide a verified source release and its provenance explicitly.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SourceRelease(StrictModel):
    source_id: str = Field(min_length=1, max_length=100)
    publisher: str = Field(min_length=1, max_length=200)
    product: str = Field(min_length=1, max_length=300)
    release: str = Field(min_length=1, max_length=100)
    source_url: str = Field(min_length=1, max_length=2000)
    retrieved_at: date
    license_name: str | None = None
    license_url: str | None = None
    checksum_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")


class AdministrativeUnit(StrictModel):
    unit_id: str = Field(min_length=1, max_length=100)
    level: Literal["country", "state", "ut", "district", "subdistrict", "village"]
    name: str = Field(min_length=1, max_length=300)
    parent_unit_id: str | None = Field(default=None, max_length=100)


class UnitIdentifier(StrictModel):
    unit_id: str = Field(min_length=1, max_length=100)
    scheme: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=100)
    source_release_id: str = Field(min_length=1, max_length=100)
    valid_from: date | None = None
    valid_to: date | None = None

    @model_validator(mode="after")
    def check_validity(self) -> "UnitIdentifier":
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ValueError("valid_to must be on or after valid_from")
        return self


Position = Annotated[list[float], Field(min_length=2, max_length=3)]
LinearRing = list[Position]
PolygonCoordinates = list[LinearRing]
MultiPolygonCoordinates = list[PolygonCoordinates]


class BoundaryGeometry(StrictModel):
    type: Literal["Polygon", "MultiPolygon"]
    coordinates: PolygonCoordinates | MultiPolygonCoordinates

    @field_validator("coordinates")
    @classmethod
    def validate_positions(cls, coordinates):
        def walk(node):
            if isinstance(node, list) and node and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in node):
                if len(node) not in (2, 3):
                    raise ValueError("positions must have two or three ordinates")
                lon, lat = node[:2]
                if not math.isfinite(lon) or not math.isfinite(lat):
                    raise ValueError("coordinates must be finite")
                if not -180 <= lon <= 180 or not -90 <= lat <= 90:
                    raise ValueError("coordinates must be longitude/latitude in EPSG:4326 range")
            elif isinstance(node, list):
                for child in node:
                    walk(child)
            else:
                raise ValueError("invalid GeoJSON coordinate nesting")

        walk(coordinates)
        return coordinates

    @model_validator(mode="after")
    def check_type_nesting(self) -> "BoundaryGeometry":
        depth = 3 if self.type == "Polygon" else 4

        def is_position(node):
            return isinstance(node, list) and len(node) in (2, 3) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in node
            )

        def has_depth(node, levels):
            if levels == 1:
                return (
                    isinstance(node, list)
                    and len(node) >= 4
                    and all(is_position(p) for p in node)
                    and node[0] == node[-1]
                )
            return isinstance(node, list) and bool(node) and all(has_depth(child, levels - 1) for child in node)

        if not has_depth(self.coordinates, depth):
            raise ValueError(f"coordinates do not match GeoJSON {self.type} nesting")
        return self


class BoundaryVersion(StrictModel):
    unit_id: str = Field(min_length=1, max_length=100)
    source_release_id: str = Field(min_length=1, max_length=100)
    source_crs: str = Field(min_length=1, max_length=100)
    normalized_crs: Literal["EPSG:4326"]
    effective_from: date | None = None
    effective_to: date | None = None
    geometry: BoundaryGeometry

    @model_validator(mode="after")
    def check_validity(self) -> "BoundaryVersion":
        if self.effective_from and self.effective_to and self.effective_to < self.effective_from:
            raise ValueError("effective_to must be on or after effective_from")
        return self
