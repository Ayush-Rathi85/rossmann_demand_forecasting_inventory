# Data Quality Note — Rossmann Store Sales

- **Raw Merged Rows:** 1,017,209 store-days across 1,115 stores (`2013-01-01` to `2015-07-31`).
- **Closed Days Filtered from Training:** 172,817 rows (`Open == 0`, sales = €0) and 54 open zero-sale anomalies, leaving 844,338 active training rows (83.01%). Closed days are predicted deterministically as `0`.
- **Missing Store Metadata:** `CompetitionDistance` (3 missing, imputed with `100000` + missingness indicator), `CompetitionOpenSinceMonth/Year` (354 missing, tenure set to 0), `Promo2SinceWeek/Year/Interval` (544 missing where `Promo2 == 0`).
- **Long Closure Streaks (>=90 days):** 180 stores have an extended gap in Jul–Dec 2014 (store refurbishment batch). These stores are retained in the global model, with rolling-origin store statistics computed from available pre-cutoff open days.
