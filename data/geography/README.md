# Geography verification data

`manifest.json` records actual source attempts and technical validation. The
Survey of India archive and extracted source files are retained under
`source/` and `processed/`, but both directories are ignored by Git. They are
not a production geography database. LGD data has not been downloaded, and no
district API should treat the boundary IDs as reconciled until the LGD snapshot
is obtained and matched.

The SoI district source is only partially verified: its shapefile geometry and
metadata were inspected, but 31 features have unresolved/non-LGD identifiers,
the shapefile `.prj` does not exactly match the EPSG code stated by its metadata
workbook, and the package is copyright-restricted pending permission review.
