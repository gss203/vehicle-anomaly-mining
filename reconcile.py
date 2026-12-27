import numpy as np
import pandas as pd

import mine_sql
from mine_pandas import RULES, find_blocks


def main():
    df = pd.read_csv("vehicle_timeseries.csv")
    conn = mine_sql.build_db(df)
    sql_masks = mine_sql.run_sql_rules(conn, len(df))

    rows = []
    diffs = []
    for name, fn in RULES:
        a = fn(df)
        b = sql_masks[name]
        diff_idx = np.nonzero(a != b)[0]
        rows.append({
            "fault_type": name,
            "A_hits": int(a.sum()),
            "B_hits": int(b.sum()),
            "A_blocks": len(find_blocks(a)),
            "B_blocks": len(find_blocks(b)),
            "diff_rows": len(diff_idx),
        })
        for i in diff_idx:
            diffs.append((name, int(i), bool(a[i]), bool(b[i])))

    print(pd.DataFrame(rows).to_string(index=False))
    print()
    if not diffs:
        print("A/B MATCH: 0 diff rows")
        return 0

    print(f"A/B MISMATCH: {len(diffs)} diff rows (first 20):")
    for name, i, a_flag, b_flag in diffs[:20]:
        r = df.iloc[i]
        print(
            f"  {name} row_id={i} ts={r['timestamp']:.1f} A={a_flag} B={b_flag} "
            f"speed={r['speed']:.2f} accel={r['accel']:.2f} "
            f"lat={r['lat']:.6f} lon={r['lon']:.6f} "
            f"front_rel_speed={r['front_rel_speed']:.1f} aeb={int(r['aeb'])}"
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())