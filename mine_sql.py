import sqlite3

import numpy as np
import pandas as pd

from rules import M_PER_DEG_LAT, M_PER_DEG_LON, count_blocks

# LAG() 是 SQL 的窗口函数：取当前行往前数第 N 行（默认 N=1，即上一行）的某个列值。

RULE1_SQL = """
WITH step AS (
    SELECT row_id, speed,
           (lat - LAG(lat) OVER (ORDER BY row_id)) * ? AS dy_m,
           (lon - LAG(lon) OVER (ORDER BY row_id)) * ? AS dx_m
    FROM vehicle
)
SELECT row_id
FROM step
WHERE speed < 1
  AND sqrt(dy_m * dy_m + dx_m * dx_m) > 5
ORDER BY row_id
"""

RULE2_SQL = """
SELECT row_id
FROM vehicle
WHERE aeb = 1 AND front_rel_speed < 20
ORDER BY row_id
"""

RULE3_SQL = """
WITH step AS (
    SELECT row_id, timestamp, speed,
           LAG(timestamp) OVER (ORDER BY row_id) AS prev_ts,
           LAG(speed) OVER (ORDER BY row_id) AS prev_v,
           LAG(accel) OVER (ORDER BY row_id) AS prev_a
    FROM vehicle
)
SELECT row_id
FROM step
WHERE prev_ts IS NOT NULL
  AND abs((timestamp - prev_ts) - 0.1) < 1e-6
  AND abs((prev_v + prev_a * 3.6 * 0.1) - speed) > 5
ORDER BY row_id
"""

RULE4_SQL = """
WITH step AS (
    SELECT row_id,
           timestamp - LAG(timestamp) OVER (ORDER BY row_id) AS dt
    FROM vehicle
)
SELECT row_id
FROM step
WHERE dt > 0.5
ORDER BY row_id
"""

RULE5_SQL = """
WITH step AS (
    SELECT row_id,
           timestamp - LAG(timestamp) OVER (ORDER BY row_id) AS dt
    FROM vehicle
)
SELECT row_id
FROM step
WHERE dt < 0
ORDER BY row_id
"""

RULES_SQL = [
    ("定位漂移", RULE1_SQL, (M_PER_DEG_LAT, M_PER_DEG_LON)),
    ("AEB误触发", RULE2_SQL, ()),
    ("速度-加速度矛盾", RULE3_SQL, ()),
    ("数据丢帧", RULE4_SQL, ()),
    ("时间戳乱序", RULE5_SQL, ()),
]


def build_db(df):
    conn = sqlite3.connect(":memory:")
    df.to_sql("vehicle", conn, index_label="row_id")
    return conn


def run_sql_rules(conn, n_rows):
    masks = {}
    for name, sql, params in RULES_SQL:
        rows = conn.execute(sql, params).fetchall()# rows = [(861,), (862,), (863,), ..., (99520,)] 
        mask = np.zeros(n_rows, dtype=bool)
        if rows:
            mask[[r[0] for r in rows]] = True
        masks[name] = mask
    return masks


def main():
    df = pd.read_csv("vehicle_timeseries.csv")
    conn = build_db(df)
    masks = run_sql_rules(conn, len(df))
    print(f"rows: {len(df)}")
    for name, mask in masks.items():
        print(f"{name}: {int(mask.sum())} 行 / {count_blocks(mask)} 块")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())