# IMD 0.25 degree rainfall archive

Raw annual NetCDF files belong in `raw/` and are ignored by Git. The tracked
manifest is authoritative: readers must include only `verified` entries.
`staging/` holds resumable `.part` downloads; malformed HTTP responses may be
kept in `quarantine/`. The acquisition utility revalidates existing files and
skips a verified year only when the checksum and NetCDF validation still pass.
Source endpoint: https://www.imdpune.gov.in/cmpg/Griddata/RF25.php (POST form
field `RF25` set to the calendar year). Redistribution license terms were not
confirmed in the Phase 2B audit.
