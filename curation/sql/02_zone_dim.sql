-- Zone dimension. Small (263 usable rows) but needed for two things beyond
-- pretty labels: the borough is the fallback grouping if per-zone models turn
-- out to be too sparse to train, and the airport flag isolates the regime the
-- error analysis expects to behave differently (flight-schedule-driven rather
-- than commute-driven).
--
-- 264/265 are excluded here for the same reason as in 01: they are not places.

CREATE OR REPLACE TABLE zone_dim AS
SELECT
    LocationID::INTEGER AS zone_id,
    Borough             AS borough,
    Zone                AS zone_name,
    service_zone,
    LocationID IN (132, 138, 1) AS is_airport  -- JFK, LaGuardia, Newark
FROM read_csv($zone_lookup, header = true)
WHERE LocationID NOT IN (264, 265);
