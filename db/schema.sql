-- Inspection / yield schema for WM-811K wafer maps (public data) and SYNTHETIC tool event logs.
-- Idempotent: drops and recreates everything in the current schema.

DROP VIEW IF EXISTS v_tool_health, v_defect_pareto, v_yield_by_lot CASCADE;
DROP TABLE IF EXISTS defect_class_result, wafer, lot, inspection_recipe, tool_event CASCADE;

CREATE TABLE inspection_recipe (
    recipe_id          SERIAL PRIMARY KEY,
    name               TEXT NOT NULL UNIQUE,
    classifier         TEXT NOT NULL CHECK (classifier IN ('rules', 'cnn')),
    map_resolution     INT CHECK (map_resolution > 0),
    decision_threshold NUMERIC(4, 3) CHECK (decision_threshold BETWEEN 0 AND 1),
    augmentation       BOOLEAN,
    notes              TEXT
);

CREATE TABLE lot (
    lot_id    INT PRIMARY KEY,
    lot_name  TEXT NOT NULL UNIQUE,
    die_count INT NOT NULL CHECK (die_count > 0)   -- dies per wafer, used as the product key
);

CREATE TABLE wafer (
    wafer_id     BIGINT PRIMARY KEY,
    lot_id       INT NOT NULL REFERENCES lot (lot_id),
    wafer_index  SMALLINT NOT NULL CHECK (wafer_index BETWEEN 1 AND 25),
    die_count    INT NOT NULL CHECK (die_count > 0),
    fail_count   INT NOT NULL CHECK (fail_count BETWEEN 0 AND die_count),
    die_area_cm2 DOUBLE PRECISION NOT NULL CHECK (die_area_cm2 > 0),  -- assumption: 300 mm wafer, see README
    true_label   TEXT,                                                -- NULL = unlabelled in WM-811K
    split        TEXT CHECK (split IN ('train', 'val', 'test'))
);
CREATE INDEX wafer_lot_idx ON wafer (lot_id);

CREATE TABLE defect_class_result (
    result_id       BIGSERIAL PRIMARY KEY,
    wafer_id        BIGINT NOT NULL REFERENCES wafer (wafer_id),
    recipe_id       INT NOT NULL REFERENCES inspection_recipe (recipe_id),
    predicted_class TEXT NOT NULL CHECK (predicted_class IN
        ('Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch', 'none')),
    pattern_score   REAL CHECK (pattern_score BETWEEN 0 AND 1),
    UNIQUE (wafer_id, recipe_id)
);

CREATE TABLE tool_event (
    event_id         BIGSERIAL PRIMARY KEY,
    tool_id          TEXT NOT NULL,
    state            TEXT NOT NULL CHECK (state IN
        ('PRODUCTIVE', 'STANDBY', 'ENGINEERING', 'SCHEDULED_DOWN', 'UNSCHEDULED_DOWN', 'NON_SCHEDULED')),
    start_ts         TIMESTAMPTZ NOT NULL,
    end_ts           TIMESTAMPTZ NOT NULL CHECK (end_ts >= start_ts),
    wafers_processed INT NOT NULL DEFAULT 0 CHECK (wafers_processed >= 0),
    wafers_rejected  INT NOT NULL DEFAULT 0 CHECK (wafers_rejected BETWEEN 0 AND wafers_processed),
    ideal_cycle_s    REAL NOT NULL CHECK (ideal_cycle_s > 0),
    is_synthetic     BOOLEAN NOT NULL DEFAULT TRUE CHECK (is_synthetic)  -- only synthetic logs exist here
);

-- Yield by lot: pooled die yield and Poisson-equivalent killer-defect density D = -ln(Y) / A.
CREATE VIEW v_yield_by_lot AS
SELECT l.lot_id,
       l.lot_name,
       l.die_count,
       count(*)                                         AS wafers,
       sum(w.die_count)                                 AS dies,
       sum(w.fail_count)                                AS fails,
       1 - sum(w.fail_count)::double precision / sum(w.die_count) AS die_yield,
       avg(1 - w.fail_count::double precision / w.die_count)      AS mean_wafer_yield,
       -ln(greatest(1 - sum(w.fail_count)::double precision / sum(w.die_count), 1e-6)) / avg(w.die_area_cm2)
                                                        AS defect_density_cm2
FROM lot l
JOIN wafer w ON w.lot_id = l.lot_id
GROUP BY l.lot_id, l.lot_name, l.die_count;

-- Pareto of predicted defect classes per recipe (the 'none' class is excluded).
CREATE VIEW v_defect_pareto AS
WITH c AS (
    SELECT r.name AS recipe, d.predicted_class, count(*) AS wafers
    FROM defect_class_result d
    JOIN inspection_recipe r ON r.recipe_id = d.recipe_id
    WHERE d.predicted_class <> 'none'
    GROUP BY r.name, d.predicted_class
)
SELECT recipe,
       predicted_class,
       wafers,
       100.0 * wafers / sum(wafers) OVER (PARTITION BY recipe) AS pct,
       100.0 * sum(wafers) OVER (PARTITION BY recipe ORDER BY wafers DESC, predicted_class
                                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
             / sum(wafers) OVER (PARTITION BY recipe)          AS cum_pct,
       rank() OVER (PARTITION BY recipe ORDER BY wafers DESC)  AS pareto_rank
FROM c;

-- Tool health (OEE-style) on SYNTHETIC tool events.
CREATE VIEW v_tool_health AS
WITH h AS (
    SELECT tool_id,
           sum(extract(epoch FROM end_ts - start_ts)) / 3600.0 AS total_h,
           sum(extract(epoch FROM end_ts - start_ts)) FILTER (WHERE state = 'PRODUCTIVE') / 3600.0 AS productive_h,
           coalesce(sum(extract(epoch FROM end_ts - start_ts))
                    FILTER (WHERE state IN ('NON_SCHEDULED', 'SCHEDULED_DOWN')), 0) / 3600.0 AS not_planned_h,
           coalesce(sum(extract(epoch FROM end_ts - start_ts)) FILTER (WHERE state = 'UNSCHEDULED_DOWN'), 0) / 3600.0
                                                                AS unscheduled_down_h,
           count(*) FILTER (WHERE state = 'UNSCHEDULED_DOWN')   AS n_unscheduled_downs,
           sum(wafers_processed)                                AS wafers_processed,
           sum(wafers_rejected)                                 AS wafers_rejected,
           sum(ideal_cycle_s * wafers_processed) / 3600.0       AS ideal_h,
           bool_and(is_synthetic)                               AS synthetic
    FROM tool_event
    GROUP BY tool_id
)
SELECT tool_id,
       synthetic,
       total_h,
       total_h - not_planned_h                                               AS planned_h,
       productive_h,
       productive_h / nullif(total_h - not_planned_h, 0)                    AS availability,
       ideal_h / nullif(productive_h, 0)                                    AS performance,
       (wafers_processed - wafers_rejected)::double precision / nullif(wafers_processed, 0) AS quality,
       (productive_h / nullif(total_h - not_planned_h, 0))
         * (ideal_h / nullif(productive_h, 0))
         * ((wafers_processed - wafers_rejected)::double precision / nullif(wafers_processed, 0)) AS oee,
       n_unscheduled_downs,
       productive_h / nullif(n_unscheduled_downs, 0)                       AS mtbf_h,
       unscheduled_down_h / nullif(n_unscheduled_downs, 0)                 AS mttr_h
FROM h;
