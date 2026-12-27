import numpy as np

M_PER_DEG_LAT = 111_320
M_PER_DEG_LON = 111_320 * np.cos(np.radians(23.1291))


def count_blocks(mask):
    """连续被命中的行合并为 1 个事件块，返回块数。"""
    m = mask.astype(int)
    return int((np.diff(np.concatenate([[0], m])) == 1).sum())


def rule1_gps_drift(df):
    """规则 1：定位漂移 —— 停车（speed < 1）时相邻点位移 > 5 米。"""
    v = df["speed"].to_numpy()
    lat = df["lat"].to_numpy()
    lon = df["lon"].to_numpy()
    dy = np.diff(lat) * M_PER_DEG_LAT
    dx = np.diff(lon) * M_PER_DEG_LON
    disp = np.hypot(dx, dy)
    return np.concatenate([[False], (v < 1)[1:] & (disp > 5)])


def rule2_aeb_false(df):
    """规则 2：AEB 误触发 —— aeb=1 但前向相对速度 < 20 km/h。"""
    aeb = df["aeb"].to_numpy()
    fr = df["front_rel_speed"].to_numpy()
    return (aeb == 1) & (fr < 20)
 
 
def rule3_speed_accel_conflict(df):
    """规则 3：速度-加速度矛盾 —— 上一行积分出的速度与实际速度差 > 5 km/h。"""
    ts = df["timestamp"].to_numpy()
    v = df["speed"].to_numpy()
    a = df["accel"].to_numpy()
    dt = np.diff(ts)
    ok = np.abs(dt - 0.1) < 1e-6
    v_pred = v[:-1] + a[:-1] * 3.6 * 0.1
    return np.concatenate([[False], ok & (np.abs(v_pred - v[1:]) > 5)])


def rule4_dropped_frames(df):
    """规则 4：数据丢帧 —— 相邻时间戳间隔 > 0.5 秒。"""
    dt = np.diff(df["timestamp"].to_numpy())
    return np.concatenate([[False], dt > 0.5])


def rule5_timestamp_disorder(df):
    """规则 5：时间戳乱序 —— 相邻时间戳间隔 < 0（时间倒流）。"""
    dt = np.diff(df["timestamp"].to_numpy())
    return np.concatenate([[False], dt < 0])