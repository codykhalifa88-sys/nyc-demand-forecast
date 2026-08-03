-- Trips -> one row per (zone, UTC hour), with the ride count and the median
-- fare that the business-cost metric later prices under-forecasting against.
--
-- Three non-obvious clauses, each protecting against a defect found by
-- actually running this (see docs/evidence/01):
--
-- 1. union_by_name=true
--    The corpus is not schema-stable. 2023 files have `airport_fee`; 2025+
--    files have `Airport_fee` and add `cbd_congestion_fee`. union_by_name
--    reconciles the casing (DuckDB identifiers are case-insensitive) and
--    NULL-fills the added column. Without it the read fails outright.
--
-- 2. The filename/month agreement predicate
--    TLC files contain a small number of records whose pickup timestamp lies
--    outside the file's own month -- including trips dated 2008 and 2009.
--    Only ~0.0016% of rows, but they set min(hour_start) to 2009-01-01, and a
--    date spine built from min..max would then generate 265 zones x 17 years
--    x 8760 hours = ~39M mostly-empty rows instead of ~7.9M. That is a 5x
--    blowup that breaches the memory budget. Each row must therefore agree
--    with the month of the file it came from.
--
-- 3. AT TIME ZONE 'America/New_York'
--    tpep_pickup_datetime is naive LOCAL New York time. Bucketing it directly
--    is wrong twice a year: spring-forward invents an empty hour that rolling
--    means then average in, and fall-back duplicates 01:00-02:00 and
--    double-counts it. Converting to a UTC instant first makes every bucket
--    exactly one real hour. Local hour-of-day/week are recovered later as
--    derived features, which is the correct direction to do it in.

CREATE OR REPLACE TABLE demand_hourly AS
WITH trips AS (
    SELECT
        PULocationID AS zone_id,
        date_trunc('hour', tpep_pickup_datetime AT TIME ZONE 'America/New_York') AS hour_start,
        total_amount
    FROM read_parquet($files, union_by_name = true, filename = true)
    WHERE PULocationID IS NOT NULL
      -- 264 = "Unknown", 265 = "Outside of NYC". Neither is a real location
      -- and both would otherwise appear as high-volume pseudo-zones.
      AND PULocationID NOT IN (264, 265)
      AND tpep_pickup_datetime IS NOT NULL
      AND total_amount IS NOT NULL
      AND strftime(tpep_pickup_datetime, '%Y-%m') = regexp_extract(filename, '(\d{4}-\d{2})', 1)
)
SELECT
    zone_id,
    hour_start,
    count(*)::INTEGER      AS rides,
    median(total_amount)::FLOAT AS median_fare
FROM trips
GROUP BY zone_id, hour_start;
