import numpy as np
import pandas as pd

HZ = 10           # 采样率 10Hz：每行 0.1 秒
DT = 1 / HZ       # 0.1 秒
N = 100_000       # 总行数
SEED = 42         # 随机种子，保证两次跑出一模一样的数据

rng = np.random.default_rng(SEED)

timestamp = np.arange(N) * DT   # 时间戳：0.0, 0.1, 0.2, ... 到 9999.9 秒

def build_speed(n, rng):
    """造一段正常行驶的速度曲线：停车 -> 加速 -> 巡航 -> 减速 -> 停车，循环"""
    out = []
    while len(out) < n:
        out.extend([0.0] * int(rng.uniform(5, 15) * HZ))        # 停车 5~15 秒
        target = rng.uniform(30, 70)                             # 这趟要到多少 km/h
        for k in range(1, 8 * HZ + 1):                           # 加速 8 秒
            out.append(target * k / (8 * HZ))
        cruise = int(rng.uniform(20, 60) * HZ)                   # 巡航 20~60 秒
        raw = rng.normal(0, 0.8, cruise)                         # 逐行独立噪声
        noise = np.convolve(raw, np.ones(5) / 5, mode="same")    # 5 点滑动平均 -> 平滑
        out.extend(target + noise)
        v_end = out[-1]                                          # 减速从巡航实际末速开始
        for k in range(1, 8 * HZ + 1):                           # 减速 8 秒
            out.append(v_end * (1 - k / (8 * HZ)))
    return np.array(out[:n])

speed = build_speed(N, rng)

print(len(speed), speed.min(), round(speed.max(), 1))
print(speed[:30].round(1))

# accel：由 speed 差分导出（单位换算：km/h ÷ 3.6 = m/s，再 ÷ 0.1 s）
accel = np.zeros(N)
accel[:-1] = np.diff(speed) / 3.6 / DT
accel[-1] = accel[-2]          # 最后一行没有"下一行"，沿用前值

# 自检：正常数据应满足 speed[i] + accel[i]*3.6*0.1 == speed[i+1]
err = np.abs(speed[:-1] + accel[:-1] * 3.6 * DT - speed[1:]).max()
print("accel 范围", round(accel.min(), 2), round(accel.max(), 2))
print("|accel|>3 的行数", int((np.abs(accel) > 3).sum()), "/ 期望 0")
print("自洽最大误差", err)
print(accel[:80].round(2))

# steering：每 5 秒换一个随机目标角，段内线性插值 -> 平滑转向，幅度约 ±30 度
def build_steering(n, rng):
    STEP = 50                                   # 每 5 秒（50 行）设一个目标角
    knots = rng.uniform(-30, 30, n // STEP + 2)
    x = np.arange(len(knots)) * STEP
    return np.interp(np.arange(n), x, knots)

steering = build_steering(N, rng)

# lat/lon：从广州起点按 speed 与航向积分（把 steering 当作航向角）
LAT0, LON0 = 23.1291, 113.2644
M_PER_DEG_LAT = 111_320                              # 1 度纬度 ≈ 111.32 km
M_PER_DEG_LON = 111_320 * np.cos(np.radians(LAT0))   # 经度越往北越窄，要乘 cos(纬度)

d = speed / 3.6 * DT                                 # 每步行进米数 = m/s × 0.1 s
theta = np.radians(steering)                         # steering 是度数（±30°），但 np.cos / np.sin 只接受弧度，所以先转换
north = np.concatenate([[0.0], d[:-1] * np.cos(theta[:-1])])
east  = np.concatenate([[0.0], d[:-1] * np.sin(theta[:-1])])
lat = LAT0 + np.cumsum(north) / M_PER_DEG_LAT
lon = LON0 + np.cumsum(east) / M_PER_DEG_LON

print("steering 范围", round(steering.min(), 1), round(steering.max(), 1))
print("lat 范围", round(lat.min(), 4), round(lat.max(), 4))
print("lon 范围", round(lon.min(), 4), round(lon.max(), 4))
print("总里程 km", round(d.sum() / 1000, 1))
print(lat[:3].round(6), lon[:3].round(6))

# front_rel_speed：前向相对速度，正常 30~100 km/h
# 指本车与前方车辆的相对速度，数值大 = 正在快速接近前车（危险、该刹车）；数值小 = 两者速度接近（安全）。
front_rel_speed = rng.uniform(30, 100, N)

# aeb：正常全 0；另加 15 次"真触发"（aeb=1 且相对速度高）—— 规则 2 的反例
aeb = np.zeros(N, dtype=int)
cand = np.nonzero(speed >= 20)[0]                      # 只在行驶中挑，停车不触发
true_aeb_idx = np.sort(rng.choice(cand, size=15, replace=False))
aeb[true_aeb_idx] = 1

print("front_rel_speed 范围", round(front_rel_speed.min(), 1), round(front_rel_speed.max(), 1))
print("真触发行数", int(aeb.sum()), "位置样例", true_aeb_idx[:5])
print("真触发处相对速度", front_rel_speed[true_aeb_idx][:5].round(1))
print("真触发最小间隔", int(np.diff(true_aeb_idx).min()))

# ---- 故障 1：定位漂移（20 段，每段 10~30 行，落在 speed≈0 的停车段内）----
is_park = np.concatenate([[0], (speed < 1).astype(int), [0]])
edges = np.diff(is_park)
starts = np.nonzero(edges == 1)[0]                # 每段停车的第一行
ends = np.nonzero(edges == -1)[0]                 # 每段停车的结束行（不含）
runs = [(a, b) for a, b in zip(starts, ends) if b - a >= 40]

pick = np.sort(rng.choice(len(runs), size=20, replace=False))
drift_rows = 0
for j in pick:
    a, b = runs[j]
    L = int(rng.integers(10, 31))                          # 每段 10~30 行
    i0 = a + 1 + int(rng.integers(0, b - a - L - 1))       # 决定漂移从哪一行开始，也就是起点 i0。段前后各留 ≥1 行干净停车，a + 1：最小从停车段的第二行开始，意思是停车段第一行（第 a 行）留着不动，保证漂移前面有一行干净的停车行；
                                                           # 后面的随机数决定往后挪多少行。rng.integers(0, b - a - L - 1) 的取值范围是 0 到 b - a - L - 2，上限取不到，加了 -1 就是为了留出尾部空间。
    s = rng.uniform(8, 20)                                 # 每步漂 8~20 米（> 5 米阈值）
    phi = rng.uniform(0, 2 * np.pi)                        # 随机漂移方向
    ks = np.arange(1, L + 1)                               # 生成步数序列，例如：第 1 行漂 1 步，第 2 行漂 2 步……第 L 行漂 L 步 → 累计偏移逐行线性增加
    lat[i0:i0 + L] += ks * s * np.cos(phi) / M_PER_DEG_LAT
    lon[i0:i0 + L] += ks * s * np.sin(phi) / M_PER_DEG_LON
    drift_rows += L

# 自检：照 W3 规则 1 的口径数事件块
dy = np.diff(lat) * M_PER_DEG_LAT
dx = np.diff(lon) * M_PER_DEG_LON
disp = np.hypot(dx, dy)                                    # disp[i] = 第 i 行到 i+1 行的位移
flag = np.concatenate([[False], (speed < 1)[1:] & (disp > 5)])
blocks = int((np.diff(np.concatenate([[0], flag.astype(int)])) == 1).sum())
print("停车段数量(>=40行)", len(runs))
print("注入漂移", len(pick), "段 /", drift_rows, "行；规则 1 命中", int(flag.sum()), "行 /", blocks, "个事件块")

# ---- 故障 2：AEB 误触发（25 次：aeb=1 但 front_rel_speed 很低）----
cand_w = np.nonzero((speed >= 20) & (aeb == 0))[0]      # 行驶中、且不是那 15 次真触发
mis_idx = np.sort(rng.choice(cand_w, size=25, replace=False))
aeb[mis_idx] = 1
front_rel_speed[mis_idx] = rng.uniform(5, 15, 25)       # 很低，< 20 阈值

# 自检：照 W3 规则 2 的口径数事件块
flag2 = (aeb == 1) & (front_rel_speed < 20)
blocks2 = int((np.diff(np.concatenate([[0], flag2.astype(int)])) == 1).sum())
print("误触发", len(mis_idx), "次，最小间隔", int(np.diff(mis_idx).min()))
print("规则 2 命中", int(flag2.sum()), "行 /", blocks2, "个事件块")

# ---- 故障 3：速度-加速度矛盾（15 处：某行 speed 突跳 +30 km/h，accel 不动）----
cand_j = np.nonzero((speed >= 20) & (aeb == 0))[0]
jump_idx = np.sort(rng.choice(cand_j, size=15, replace=False))
speed[jump_idx] += 30.0                # 只改 speed，accel 故意不重算

# 自检：照 W3 规则 3 的口径（由上一行积分出的 v，与实际差 > 5 km/h）
v_pred = speed[:-1] + accel[:-1] * 3.6 * DT
flag3 = np.concatenate([[False], np.abs(v_pred - speed[1:]) > 5])
blocks3 = int((np.diff(np.concatenate([[0], flag3.astype(int)])) == 1).sum())
print("矛盾", len(jump_idx), "处，最小间隔", int(np.diff(jump_idx).min()))
print("规则 3 命中", int(flag3.sum()), "行 /", blocks3, "个事件块")

# ---- 故障 5：时间戳乱序（10 处：交换相邻两行的 timestamp）----
near_jump = np.zeros(N, bool)
for j in jump_idx:
    near_jump[max(0, j - 2):j + 3] = True
cand_s = (speed >= 20) & (aeb == 0) & ~near_jump
swap_idx = np.sort(rng.choice(np.nonzero(cand_s)[0], size=10, replace=False))
for k in swap_idx:
    timestamp[k], timestamp[k + 1] = timestamp[k + 1], timestamp[k]

# 自检：照 W3 规则 5 的口径（Δt < 0 即非单调递增）
dt0 = np.diff(timestamp)
print("乱序", len(swap_idx), "处，最小间隔", int(np.diff(swap_idx).min()))
print("规则 5 命中", int((dt0 < 0).sum()), "行")

# ---- 故障 4：数据丢帧（200 次，每次删 5~10 连续行）----
prot = np.zeros(N, bool)                               # 不能删的行，把所有此前注入的故障行（以及它们的邻居）都标成“不能删”。prot[k] = True 表示第 k 行不能删。
for j in pick:                                         # 漂移所在的整段停车不碰
    a, b = runs[j]
    prot[a:b + 1] = True

def mark(mask, idx, pad=1):                           # 把 mask 中 idx 里的每个行号 i 以及它前后 pad 行都标 True
    for i in idx:                                     # mask：要涂的布尔数组（这里传 prot），idx：行号列表/数组（要保护的中心点），pad：半径，默认 1 → 每处保护 3 行
        mask[max(0, i - pad):i + pad + 1] = True

mark(prot, true_aeb_idx); mark(prot, mis_idx)         # 15个aeb真触发的行号，25个aeb误触发行号
mark(prot, jump_idx, pad=2); mark(prot, swap_idx, pad=2)        # 15个速度突跳的行号，10个时间戳乱序的行号

del_mask = np.zeros(N, bool)
L_list = rng.integers(5, 11, size=200)                 # 每次删 5~10 行
k = 0
while k < 200:
    L = int(L_list[k])                                 # s 是 start（起点） —— 这一轮要删除的那段连续行的起始行号。
    s = int(rng.integers(1, N - L - 1))                                     # (1, N - L - 1) 给的是半开区间 [1, N-L-1)，即 1 ~ N-L-2
    if prot[s - 1:s + L + 1].any() or del_mask[s - 1:s + L + 1].any():      #下限 1：下面要检查 s - 1（删块前一行），得保证 s-1 >= 0，所以 s 最小取 1。上限 N-L-1：要保证删块 [s, s+L) 不超出数组末尾（需要 s+L <= N），但还要检查 s+L（删块后一行）也不越界，所以留了 cushier 的边界。
        continue                                                            # 前后各多看 1 行（s-1 和 s+L）的作用：让删块与保护区、其他删块之间至少留 1 行空隙，既不碰故障行，也不让两次删帧贴在一起连成一个大缺口
    del_mask[s:s + L] = True                                                # 若里面碰到保护行 prot=True，或已被删过 del_mask=True，本轮作废重抽，k 不变，否则做删除标记，k +=1
    k += 1                                                                  # any() 判断的是：数组里有没有「至少一个是 True」，只要有一个 True → 返回 True

keep = ~del_mask
timestamp = timestamp[keep]; speed = speed[keep]; accel = accel[keep]
steering = steering[keep]; lat = lat[keep]; lon = lon[keep]
front_rel_speed = front_rel_speed[keep]; aeb = aeb[keep]

dt = np.diff(timestamp)
flag4 = np.concatenate([[False], dt > 0.5])                                     # flag4.astype(int)作用是bool → 0/1，np.concatenate([[0], ...])前面补个 0，
blocks4 = int((np.diff(np.concatenate([[0], flag4.astype(int)])) == 1).sum())   # np.diff(...)后一个减前一个，只有「0→1」得 +1、1→0 得 −1，== 1找每段 True 的起点
print("删帧 200 段，共删", int(del_mask.sum()), "行，剩", int(keep.sum()), "行")
print("规则 4 命中", int(flag4.sum()), "行 /", blocks4, "个事件块")

# ---- 写入文件：vehicle_timeseries.csv + ground_truth.csv ----
df = pd.DataFrame({
    "timestamp": timestamp.round(1),
    "speed": speed.round(2),
    "accel": accel.round(2),
    "steering": steering.round(2),
    "lat": lat.round(6),
    "lon": lon.round(6),
    "front_rel_speed": front_rel_speed.round(1),
    "aeb": aeb,
})
df.to_csv("vehicle_timeseries.csv", index=False)

gt = pd.DataFrame({
    "fault_type": ["定位漂移", "AEB误触发", "速度-加速度矛盾", "数据丢帧", "时间戳乱序"],
    "count": [20, 25, 15, 200, 10],
})
gt.to_csv("ground_truth.csv", index=False)

# 最终自检：在要落盘的 df 上把 5 条规则完整核一遍（W3 预演）
ts = df["timestamp"].to_numpy(); v = df["speed"].to_numpy(); a = df["accel"].to_numpy()
dt = np.diff(ts)
dy = np.diff(df["lat"].to_numpy()) * M_PER_DEG_LAT
dx = np.diff(df["lon"].to_numpy()) * M_PER_DEG_LON
f1 = np.concatenate([[False], (v < 1)[1:] & (np.hypot(dx, dy) > 5)])
f2 = (df["aeb"].to_numpy() == 1) & (df["front_rel_speed"].to_numpy() < 20)
ok = np.abs(dt - 0.1) < 1e-6
f3 = np.concatenate([[False], ok & (np.abs(v[:-1] + a[:-1] * 3.6 * DT - v[1:]) > 5)])
f4 = np.concatenate([[False], dt > 0.5])
f5 = np.concatenate([[False], dt < 0])

def count_blocks(f):
    return int((np.diff(np.concatenate([[0], f.astype(int)])) == 1).sum())

for name, f in [("定位漂移", f1), ("AEB误触发", f2), ("速度-加速度矛盾", f3), ("数据丢帧", f4), ("时间戳乱序", f5)]:
    print(name, "命中", int(f.sum()), "行 /", count_blocks(f), "个事件块")

print(df.shape)
print(df.head(3).to_string())