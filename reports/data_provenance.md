# CityCare Data Provenance & Attribution

- **Source Dataset:** NYC 311 Service Requests (Official NYC Open Data)
- **Official Portal:** https://www.nyc.gov/site/311/about/311-data.page
- **API Endpoint:** https://data.cityofnewyork.us/resource/erm2-nwe9.csv
- **Geographic Scope:** New York City (5 Boroughs: Manhattan, Brooklyn, Queens, Bronx, Staten Island)
- **Last Processed (UTC):** 2026-12-23 08:59:37 UTC

## Dataset Summary
- **Raw Records Loaded:** 16,741
- **Cleaned Records Retained:** 16,432
- **Duplicate Records Removed:** 309
- **Invalid Negative Repair Durations Excluded:** 17
- **Observed Date Range:** 2026-09-24 00:00:04 to 2026-12-22 02:00:55
- **Available Canonical Columns:** Created Date, Closed Date, Complaint Type, Borough, Agency, Location Type, Status, Latitude, Longitude

## Privacy, Ethics & Limitations
- Only structured operational fields are used; free-text complaint descriptions and personal/address identifiers are excluded.
- **Geographic Attribution:** All coordinates, boroughs, agencies, and predictions reflect **New York City** municipal operations and must **not** be presented or interpreted as Indian city measurements.
- **Reporting Bias:** Historical 311 volumes reflect resident reporting behavior as well as actual infrastructure faults.
- **Decision Support:** Model outputs are statistical decision-support estimates, not guaranteed maintenance schedules or outcomes.
