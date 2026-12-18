-- Tiny DuckDB fixture used by the offline smoke test, not historical research data.
CREATE TABLE events (event_id VARCHAR, place VARCHAR, date_start DATE);
INSERT INTO events VALUES ('cajamarca_1532', 'Cajamarca', DATE '1532-11-16');
CREATE TABLE narrative (event_id VARCHAR, body VARCHAR);
INSERT INTO narrative VALUES ('cajamarca_1532', 'a retelling');
