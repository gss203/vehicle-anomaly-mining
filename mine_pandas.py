import numpy as np
import pandas as pd

import rules


RULES = [
    ("定位漂移", rules.rule1_gps_drift),
    ("AEB误触发", rules.rule2_aeb_false),
    ("速度-加速度矛盾", rules.rule3_speed_accel_conflict),
    ("数据丢帧", rules.rule4_dropped_frames),
    ("时间戳乱序", rules.rule5_timestamp_disorder),
]


def find_blocks(mask):
    """把布尔掩码中连续 True 的行合并为事件块，返回 [(start, end), ...]（含两端行号）。"""
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def main():
    df = pd.read_csv("vehicle_timeseries.csv")
    gt = pd.read_csv("ground_truth.csv")
    ts = df["timestamp"].to_numpy()
    print(f"rows: {len(df)}")
    rows = []
    for name, fn in RULES:
        mask = fn(df)
        blocks = find_blocks(mask)
        gt_count = int(gt.loc[gt["fault_type"] == name, "count"].iloc[0])
        s, e = blocks[0]
        rows.append({
            "fault_type": name,
            "gt_count": gt_count,
            "detected_blocks": len(blocks),
            "hit_rows": int(mask.sum()),
            "recall": round(len(blocks) / gt_count, 3),
            "first_block_rows": f"{s}-{e}",
            "first_block_ts": f"{ts[s]:.1f}-{ts[e]:.1f}",
        })
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    all_match = bool((summary["detected_blocks"] == summary["gt_count"]).all())
    print()
    print("recall: all 100%" if all_match else "recall: MISMATCH")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())