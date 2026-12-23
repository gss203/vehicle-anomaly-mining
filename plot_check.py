import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # 不弹窗口，直接存 PNG
import matplotlib.pyplot as plt

df = pd.read_csv("vehicle_timeseries.csv")
ts = df["timestamp"].to_numpy(); v = df["speed"].to_numpy(); a = df["accel"].to_numpy()
fr = df["front_rel_speed"].to_numpy(); aeb = df["aeb"].to_numpy()
lat = df["lat"].to_numpy(); lon = df["lon"].to_numpy()
dt = np.diff(ts)

M_PER_DEG_LAT = 111_320
M_PER_DEG_LON = 111_320 * np.cos(np.radians(23.1291))
disp = np.hypot(np.diff(lat) * M_PER_DEG_LAT, np.diff(lon) * M_PER_DEG_LON)

f1 = np.concatenate([[False], (v < 1)[1:] & (disp > 5)])
f2 = (aeb == 1) & (fr < 20)
f3 = np.concatenate([[False], (np.abs(dt - 0.1) < 1e-6) & (np.abs(v[:-1] + a[:-1] * 0.36 - v[1:]) > 5)])
f4 = np.concatenate([[False], dt > 0.5])
f5 = np.concatenate([[False], dt < 0])

i1 = int(np.argmax(f1)); i2 = int(np.argmax(f2)); i3 = int(np.argmax(f3))
i4 = int(np.argmax(f4)); i5 = int(np.argmax(f5))
print("sample rows:", i1, i2, i3, i4, i5)

os.makedirs("figs", exist_ok=True)

# 图 1：speed 全览 + 前 300 s 放大
fig, ax = plt.subplots(2, 1, figsize=(12, 6))
ax[0].plot(ts, v, lw=0.3)
ax[0].set_title("speed overview: 98495 rows / 10000 s (stop-accel-cruise-decel loop)")
ax[0].set_xlabel("timestamp (s)"); ax[0].set_ylabel("speed (km/h)")
n300 = int(np.searchsorted(ts, 300))
ax[1].plot(ts[:n300], v[:n300], lw=0.8)
ax[1].set_title("zoom: first 300 s")
ax[1].set_xlabel("timestamp (s)"); ax[1].set_ylabel("speed (km/h)")
fig.tight_layout()
fig.savefig("figs/overview_speed.png", dpi=110)
plt.close(fig)

# 图 2：5 类故障各一个样例 + Δt 异常总览
fig, ax = plt.subplots(3, 2, figsize=(13, 11))

s, e = i1 - 60, i1 + 60
ax[0, 0].plot(lon[s:e], lat[s:e], "-o", ms=3, lw=0.8)
ax[0, 0].set_title(f"fault1 GPS drift sample (rows {s}..{e}, speed<1)")
ax[0, 0].set_xlabel("lon"); ax[0, 0].set_ylabel("lat")

hit = np.nonzero(aeb == 1)[0]
ax[0, 1].scatter(hit, fr[hit], s=20, c=["red" if x < 20 else "green" for x in fr[hit]])
ax[0, 1].axhline(20, color="gray", ls="--", lw=1)
ax[0, 1].set_title("fault2 AEB: aeb==1 rows (red: fr<20 false; green: true)")
ax[0, 1].set_xlabel("row index"); ax[0, 1].set_ylabel("front_rel_speed (km/h)")

s, e = i3 - 30, i3 + 30
pred = np.concatenate([[np.nan], v[:-1] + a[:-1] * 0.36])
ax[1, 0].plot(np.arange(s, e), v[s:e], "-o", ms=3, label="actual speed")
ax[1, 0].plot(np.arange(s, e), pred[s:e], "--", label="pred from prev row")
ax[1, 0].set_title(f"fault3 speed jump +30 (row {i3}, accel not updated)")
ax[1, 0].set_xlabel("row index"); ax[1, 0].set_ylabel("speed (km/h)")
ax[1, 0].legend(fontsize=8)

s, e = i4 - 40, i4 + 40
ax[1, 1].plot(np.arange(s, e), ts[s:e], "-o", ms=3)
ax[1, 1].set_title(f"fault4 dropped frame: dt={dt[i4-1]:.1f} s at row {i4}")
ax[1, 1].set_xlabel("row index"); ax[1, 1].set_ylabel("timestamp (s)")

ks = np.arange(i5 - 4, i5 + 4)
ax[2, 0].bar(ks, dt[ks])
ax[2, 0].axhline(0, color="k", lw=0.8)
ax[2, 0].set_title(f"fault5 timestamp swap (rows {i5-1},{i5}): dt=-0.1 / +0.2")
ax[2, 0].set_xlabel("pair index k: dt[k] = ts[k+1] - ts[k]"); ax[2, 0].set_ylabel("dt (s)")

bad = np.nonzero(np.abs(dt - 0.1) > 1e-3)[0]
cols = ["tab:red" if x > 0.5 else ("tab:purple" if x < 0 else "tab:orange") for x in dt[bad]]
ax[2, 1].scatter(bad, dt[bad], s=6, c=cols)
ax[2, 1].set_title("all anomalous dt: red=gaps, purple=swap, orange=+0.2")
ax[2, 1].set_xlabel("row index"); ax[2, 1].set_ylabel("dt (s)")

fig.tight_layout()
fig.savefig("figs/fault_samples.png", dpi=110)
plt.close(fig)
print("saved: figs/overview_speed.png, figs/fault_samples.png")
print("anomalous dt:", len(bad), "| >0.5:", int((dt > 0.5).sum()), "| <0:", int((dt < 0).sum()))