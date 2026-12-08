"""Poster-matched (light, Figure 2 style) animated modelled 10-m wind field for Cyclones Mora (2017) and Hamoon (2023).

Same model as the poster's Figure 2 (wind_model.py): Holland (1980) parametric vortex
driven by the IMD RSMC New Delhi best track, Rmax from Willoughby et al. (2006).
This is a MODELLED field, not an observation, and every frame says so.

Usage:  python anim_wind.py Mora      (or Hamoon)
Output: output/anim_light/<storm>_wind.mp4, a poster-ready still of the landfall hour,
        and the final swath map.
"""
import sys, os, math, subprocess, shutil
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from style import FONT, ORANGE, TEAL
from wind_model import holland_field, KT

STORM = sys.argv[1] if len(sys.argv) > 1 else "Mora"
STEP = "20min"          # time step between frames
FPS = 9                 # slower playback
OUT = f"output/anim_light/{STORM}"
os.makedirs(OUT + "/frames", exist_ok=True)

# ---------- colours (dark "operations room" theme) ----------
BG, SEA, LANDC, COAST = "#FFFFFF", "#D6E6EF", "#ECEEF0", "#9AA7B2"
LAND_BGD = "#F7F8F9"
TXT, MUT = "#0E2239", "#56606B"
CARD, PLOTBG = "#EEF2F6", "#F7F9FB"
SWC = {"Mora": "#2E6DA4", "Hamoon": "#6A4C93"}[STORM]
SITEC = {"Anwara": "#F2A541", "Banshkhali": "#1B8A8F"}
from matplotlib.colors import to_rgba
_stops = [(0.00, "#2B5C8A", 0.0), (0.16, "#2B5C8A", 0.0), (0.28, "#3FA7B5", 0.55), (0.42, "#9ED9A0", 0.8),
          (0.56, "#F6E27A", 0.88), (0.70, "#F59A44", 0.9), (0.85, "#D7303A", 0.92), (1.00, "#7A0F2E", 0.92)]
WCMAP = LinearSegmentedColormap.from_list("wind", [(p, (*to_rgba(c)[:3], a)) for p, c, a in _stops])
GRADE = [(17, "Depression (D)"), (28, "Deep Depression (DD)"), (34, "Cyclonic Storm (CS)"),
         (48, "Severe Cyclonic Storm (SCS)"), (64, "Very Severe CS (VSCS)"), (90, "Extremely Severe CS (ESCS)")]
GCOL = ["#FFF1A8", "#FDCB6E", "#F9954A", "#EE5A32", "#C81E3A", "#7A0F2E"]
SS = [(0, 34, "TD", "#5EBAFF"), (34, 64, "TS", "#00C5D8"), (64, 83, "Cat 1", "#FFE066"), (83, 96, "Cat 2", "#FFC140"),
      (96, 113, "Cat 3", "#FF8F20"), (113, 137, "Cat 4", "#FF6040"), (137, 200, "Cat 5", "#C0305A")]
ONE_MIN = 1.05          # approx. 3-min (IMD) -> 1-min sustained wind at sea (WMO, Harper et al. 2010)
def ss_cat(kt3):
    k1 = kt3 * ONE_MIN
    for lo, hi, name, col in SS:
        if lo <= k1 < hi: return name, col, k1
    return SS[-1][2], SS[-1][3], k1
def grade(kt):
    k = max(i for i, (lo, _) in enumerate(GRADE) if kt >= lo) if kt >= 17 else 0
    return GRADE[k][1], GCOL[k]

plt.rcParams.update({"font.family": FONT, "text.color": TXT, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": COAST})

# ---------- data ----------
land = gpd.read_file("data/land_osm_bob.geojson")
upz = gpd.read_file("shapefiles/bgd_upazilas_adm3.shp")
study = gpd.read_file("shapefiles/study_area_anwara_banshkhali.shp")
cent = study.to_crs(32646).centroid.to_crs(4326)
SITES = {r["site"] if "site" in study.columns and isinstance(r["site"], str) else r["upz_name"]: (c.x, c.y)
         for (_, r), c in zip(study.iterrows(), cent)}
SITES = {("Anwara" if "nwara" in k else "Banshkhali"): v for k, v in SITES.items()}
tr = pd.read_csv("data/cyclone_tracks_imd.csv")
g = tr[tr["storm"] == STORM].dropna(subset=["msw_kt", "dp_hpa"]).copy()
g["t"] = pd.to_datetime(g["datetime_utc"])
lf = pd.read_csv("data/cyclone_landfalls_imd.csv").set_index("storm").loc[STORM]
lf_t = pd.to_datetime(lf["landfall_utc"].split(" ")[0] + " " + lf["landfall_utc"].split(" ")[1].split("-")[0])

h = g.set_index("t")[["lat", "lon", "msw_kt", "dp_hpa"]].astype(float).resample(STEP).mean().interpolate("time")
dt = pd.Timedelta(STEP).total_seconds()
h["ut"] = np.gradient(h["lon"].values) * 111.32e3 * np.cos(np.radians(h["lat"].values)) / dt
h["vt"] = np.gradient(h["lat"].values) * 110.57e3 / dt
# smooth translation (3-hourly positions give jumpy differences)
h["ut"] = h["ut"].rolling(9, center=True, min_periods=1).mean()
h["vt"] = h["vt"].rolling(9, center=True, min_periods=1).mean()

XL, YL = (85.0, 95.5), (13.5, 25.2)
LON, LAT = np.meshgrid(np.arange(XL[0], XL[1], 0.04), np.arange(YL[0], YL[1], 0.04))
QS = 14
QLON, QLAT = LON[::QS, ::QS], LAT[::QS, ::QS]

def km(a, b):
    return math.hypot((a[0] - b[0]) * 111.32 * math.cos(math.radians((a[1] + b[1]) / 2)), (a[1] - b[1]) * 110.57)

def wind_at(u, v, s, pt):
    j = int(round((pt[0] - XL[0]) / 0.04)); i = int(round((pt[1] - YL[0]) / 0.04))
    return s[i, j]

# ---------- pre-compute all fields ----------
fields, site_ts = [], {k: [] for k in SITES}
for t, p in h.iterrows():
    u, v, s = holland_field(LON, LAT, p["lon"], p["lat"], p["msw_kt"] * KT, p["dp_hpa"], p["ut"], p["vt"])
    fields.append((u, v, s))
    for k, pt in SITES.items():
        site_ts[k].append(wind_at(u, v, s, pt))
times = h.index
smax = max(max(v) for v in site_ts.values())

# ---------- static figure ----------
fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
ax = fig.add_axes([0.015, 0.03, 0.56, 0.94])
ax.set_facecolor(SEA)
land[land["A3"] != "BGD"].plot(ax=ax, color=LANDC, edgecolor="#C9D1D8", lw=0.5, zorder=1)
land[land["A3"] == "BGD"].plot(ax=ax, color=LAND_BGD, edgecolor=COAST, lw=0.7, zorder=1)
gpd.read_file("data/rivers_ne10m_bob.geojson").plot(ax=ax, color="#8DB8CE", lw=0.35, alpha=0.6, zorder=1)
ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1 / math.cos(math.radians(19.5)))
for sp in ax.spines.values(): sp.set_color(COAST)
ax.set_xticks([86, 88, 90, 92, 94]); ax.set_xticklabels([f"{v}°E" for v in [86, 88, 90, 92, 94]], fontsize=9)
ax.set_yticks([14, 16, 18, 20, 22, 24]); ax.set_yticklabels([f"{v}°N" for v in [14, 16, 18, 20, 22, 24]], fontsize=9)
ax.tick_params(length=2); ax.set_xlabel(""); ax.set_ylabel("")
halo = [pe.withStroke(linewidth=2.5, foreground="white")]
for name, xy, kw in [("BANGLADESH", (89.6, 23.7), {}), ("INDIA", (86.4, 22.6), {}), ("MYANMAR", (94.2, 21.0), {"rotation": 90}),
                     ("Bay of Bengal", (88.4, 17.5), {"style": "italic"})]:
    ax.text(*xy, name, color="#7A8794", fontsize=11, ha="center", zorder=8, path_effects=halo, **kw)
for _, r in study.iterrows():
    k = "Anwara" if "nwara" in str(r.get("site", r["upz_name"])) + str(r["upz_name"]) else "Banshkhali"
    gpd.GeoSeries([r.geometry]).plot(ax=ax, color=SITEC[k], edgecolor=TXT, lw=0.6, alpha=0.9, zorder=7)
ax.set_xlabel(""); ax.set_ylabel("")
for k, (x, y) in SITES.items():
    ax.text(x + 0.2, y + (0.12 if k == "Anwara" else -0.32), k, fontsize=10, color=TXT, weight="bold", zorder=9, path_effects=halo)

pm = ax.pcolormesh(LON, LAT, fields[0][2], cmap=WCMAP, vmin=0, vmax=42, shading="auto", zorder=3)
qv = ax.quiver(QLON, QLAT, fields[0][0][::QS, ::QS], fields[0][1][::QS, ::QS], color="#1A1F26", alpha=0.45,
               scale=900, width=0.0016, headwidth=4, zorder=4)
trail, = ax.plot([], [], color="#1A1F26", lw=1.6, zorder=6)
pts = ax.scatter([], [], s=34, edgecolor="#1A1F26", lw=0.6, zorder=6)
imd = g.reset_index(drop=True)
# IMD grade-change labels along the track (appear once the storm reaches them)
GC2 = dict(zip(["D", "DD", "CS", "SCS", "VSCS", "ESCS"], GCOL))
grade_lbls = []
prev = None
for j, r in imd.iterrows():
    if r["grade"] != prev and prev is not None:
        side = -1 if STORM == "Mora" else 1
        if r["t"] > lf_t and STORM == "Hamoon":       # weakening over land: stack labels to the east, clear of the sites
            nk = sum(1 for tg, _ in grade_lbls if tg > lf_t)
            off = (70, -6 + 26 * nk)
        else:
            off = (-46, -4) if side < 0 else (14, -18)
        tx = ax.annotate(r["grade"], (r["lon"], r["lat"]), xytext=off, textcoords="offset points",
                         fontsize=11, weight="bold", color=TXT, zorder=11, visible=False,
                         bbox=dict(boxstyle="round,pad=0.25", fc=GC2[r["grade"]], ec="#1A1F26", lw=0.6),
                         arrowprops=dict(arrowstyle="-", color="#1A1F26", lw=0.7))
        grade_lbls.append((r["t"], tx))
    prev = r["grade"]
lf_lbl = ax.annotate(f"LANDFALL\n{lf_t.strftime('%d %b %Y')}\n{lf['landfall_utc'].split(' ')[1]} UTC", (lf["lon"], lf["lat"]),
                     xytext=(30, -62), textcoords="offset points", fontsize=11, weight="bold", color="white", zorder=12, visible=False,
                     bbox=dict(boxstyle="round,pad=0.35", fc="#0E2239", ec="none"),
                     arrowprops=dict(arrowstyle="-|>", color="#0E2239", lw=1.2))
eye = ax.scatter([], [], s=110, zorder=8, edgecolor="#1A1F26", lw=1.4)
lf_star = ax.scatter([], [], marker="*", s=320, color="white", edgecolor="#1A1F26", lw=1.0, zorder=10)
sw_art = []
ax.text(0.012, 0.012, "Modelled 10-m wind (Holland 1980) from IMD best track — not observed",
        transform=ax.transAxes, fontsize=9, color=MUT, zorder=11, path_effects=halo)

date_box = ax.text(0.985, 0.975, "", transform=ax.transAxes, ha="right", va="top", fontsize=17, weight="bold", color=TXT, zorder=12,
                   bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C9D1D8", alpha=0.95))
cax = fig.add_axes([0.035, 0.94, 0.22, 0.014])
cb = fig.colorbar(pm, cax=cax, orientation="horizontal")
cb.ax.tick_params(labelsize=8, colors=MUT, length=2); cb.outline.set_edgecolor(COAST); cax.set_facecolor(SEA)
cb.set_ticks([5, 17.5, 25.7, 32.9, 40]); cb.set_ticklabels(["5", "17.5\n34 kt", "25.7\n50 kt", "32.9\n64 kt", "40"])
fig.text(0.035, 0.962, "10-m wind speed (m/s)", fontsize=9, color=MUT)

# ---------- right-hand panel ----------
X0 = 0.605
yr = {"Mora": "2017", "Hamoon": "2023"}[STORM]
fig.text(X0, 0.915, f"Cyclone {STORM.upper()} ({yr})", fontsize=30, weight="bold", color=TXT)
fig.text(X0, 0.875, "Modelled 10-m wind field approaching the Anwara–Banshkhali coast", fontsize=13, color=MUT)
t_time = fig.text(X0, 0.80, "", fontsize=22, color=TXT, weight="bold")
t_phase = fig.text(X0, 0.762, "", fontsize=13, color="#E8743B", weight="bold")

def card(x, y, label):
    fig.patches.append(plt.Rectangle((x, y), 0.18, 0.088, transform=fig.transFigure, color=CARD, zorder=0))
    fig.text(x + 0.012, y + 0.062, label, fontsize=9.5, color=MUT)
    return fig.text(x + 0.012, y + 0.016, "", fontsize=19, color=TXT, weight="bold")
c_v = card(X0, 0.645, "IMD max sustained wind (3-min)")
c_g = card(X0 + 0.195, 0.645, "IMD grade  ·  Saffir–Simpson (est.)")
c_d = card(X0, 0.545, "Eye distance to Banshkhali")
c_s = card(X0 + 0.195, 0.545, "Modelled wind at sites (A / B)")

axi = fig.add_axes([X0 + 0.03, 0.305, 0.315, 0.17], facecolor=PLOTBG)
kt1 = h["msw_kt"].values * ONE_MIN
top = max(90, kt1.max() * 1.25)
for lo, hi, name, col in SS:
    if lo < top:
        axi.axhspan(lo, min(hi, top), color=col, alpha=0.28, lw=0)
        axi.text(1.01, (lo + min(hi, top)) / 2, name, transform=axi.get_yaxis_transform(), fontsize=8.5, color=TXT, va="center", weight="bold")
ttl = (h.index - lf_t).total_seconds() / 3600
axi.plot(ttl, kt1, color="#B8C2CC", lw=1.0)
int_line, = axi.plot([], [], color=TXT, lw=2.4)
int_dot = axi.scatter([], [], s=50, color=TXT, zorder=5)
axi.axvline(0, color=TXT, lw=0.8, alpha=0.4)
axi.set_xlim(ttl[0], ttl[-1]); axi.set_ylim(0, top)
axi.set_ylabel("1-min wind (kt)", fontsize=9.5); axi.tick_params(labelsize=8.5)
for sp in ["top", "right"]: axi.spines[sp].set_visible(False)
fig.text(X0 + 0.03, 0.487, "Storm intensity on the Saffir–Simpson scale (est. from IMD)", fontsize=12, color=TXT, weight="bold")
axt = fig.add_axes([X0 + 0.03, 0.105, 0.315, 0.13], facecolor=PLOTBG)
tt = (times - lf_t).total_seconds() / 3600
for k, col in [("Anwara", SITEC["Anwara"]), ("Banshkhali", SITEC["Banshkhali"])]:
    axt.plot(tt, site_ts[k], color=col, lw=1.0, alpha=0.25)
lines = {k: axt.plot([], [], color=c, lw=2.4, label=k)[0] for k, c in [("Anwara", SITEC["Anwara"]), ("Banshkhali", SITEC["Banshkhali"])]}
for lev, lab in [(17.5, "34 kt"), (25.7, "50 kt"), (32.9, "64 kt")]:
    if lev < smax * 1.15:
        axt.axhline(lev, color="#B8C2CC", lw=0.8, ls="--"); axt.text(tt[-1], lev + 0.4, lab, fontsize=8, color=MUT, ha="right")
lf_h = 0.0
axt.axvline(lf_h, color=TXT, lw=0.8, alpha=0.4); axt.text(lf_h + 0.5, smax * 1.08, "landfall", fontsize=8, color=MUT)
cursor = axt.axvline(0, color=TXT, lw=1.2)
axt.set_xlim(tt[0], tt[-1]); axt.set_ylim(0, smax * 1.18)
axt.set_ylabel("m/s", fontsize=9.5); axt.set_xlabel("Hours relative to landfall", fontsize=9.5)
axt.tick_params(labelsize=9)
for sp in ["top", "right"]: axt.spines[sp].set_visible(False)
axt.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
fig.text(X0 + 0.03, 0.245, "Modelled wind at the two survey upazilas", fontsize=12, color=TXT, weight="bold")
fig.text(X0, 0.028, "Md Hasanur Rahman · AGU26 NH21E-2748", fontsize=9.5, color=TXT)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
leg_g = ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc=c, mec="#1A1F26", label=l) for l, c in zip(["D", "DD", "CS", "SCS", "VSCS", "ESCS"], GCOL)],
                  title="IMD grade", title_fontsize=9.5, loc="upper left", bbox_to_anchor=(0.005, 0.905), fontsize=9, ncol=2,
                  frameon=True, facecolor="white", edgecolor="#C9D1D8", framealpha=0.95)
ax.add_artist(leg_g)
ax.legend(handles=[Patch(color=SWC, alpha=a, label=f"{STORM} ≥ {l} kt (modelled swath)") for l, a in [(34, 0.14), (50, 0.26), (64, 0.42)]],
          loc="lower right", fontsize=9, frameon=True, facecolor="white", edgecolor="#C9D1D8", framealpha=0.95)
fig.text(X0, 0.008, "IMD best track · Holland (1980); Willoughby et al. (2006) · Saffir–Simpson est.: 1-min ≈ 1.05 × IMD 3-min", fontsize=8.5, color=MUT)

# ---------- frames ----------
swath = np.zeros_like(LON)
landfall_frame = 0
bks = SITES["Banshkhali"]
n = len(times)
for i, (t, p) in enumerate(h.iterrows()):
    u, v, s = fields[i]
    np.maximum(swath, s, out=swath)
    pm.set_array(s.ravel())
    qv.set_UVC(np.ma.masked_where(s[::QS, ::QS] < 7, u[::QS, ::QS]), np.ma.masked_where(s[::QS, ::QS] < 7, v[::QS, ::QS]))
    trail.set_data(h["lon"].values[: i + 1], h["lat"].values[: i + 1])
    gname, gcol = grade(p["msw_kt"])
    eye.set_offsets([[p["lon"], p["lat"]]]); eye.set_color(gcol); eye.set_edgecolor("#1A1F26")
    for a in sw_art: a.remove()
    sw_art = []
    for lev, a in [(17.5, 0.14), (25.7, 0.26), (32.9, 0.42)]:
        if swath.max() > lev:
            sw_art.append(ax.contourf(LON, LAT, swath, levels=[lev, 300], colors=[SWC], alpha=a, zorder=2))
    if swath.max() > 17.5: sw_art.append(ax.contour(LON, LAT, swath, levels=[17.5], colors=[SWC], linewidths=1.3, zorder=5))
    if swath.max() > 25.7: sw_art.append(ax.contour(LON, LAT, swath, levels=[25.7], colors=[SWC], linewidths=0.8, linestyles="--", zorder=5))
    for tg, tx in grade_lbls: tx.set_visible(t >= tg)
    done = imd[imd["t"] <= t]
    pts.set_offsets(done[["lon", "lat"]].values if len(done) else np.empty((0, 2)))
    pts.set_color([grade(k)[1] for k in done["msw_kt"]]); pts.set_edgecolor("#1A1F26")
    if t >= lf_t:
        lf_star.set_offsets([[lf["lon"], lf["lat"]]]); lf_lbl.set_visible(True)
    t_time.set_text(t.strftime("%d %b %Y  %H:%M UTC"))
    date_box.set_text(t.strftime("%d %B %Y\n%H:%M UTC"))
    ssn, ssc, k1 = ss_cat(p["msw_kt"])
    int_line.set_data(ttl[: i + 1], kt1[: i + 1]); int_dot.set_offsets([[ttl[i], kt1[i]]]); int_dot.set_color(ssc); int_dot.set_edgecolor(TXT)
    dtl = (t - lf_t).total_seconds() / 3600
    t_phase.set_text(f"{-dtl:.0f} h before landfall" if dtl < -0.5 else ("LANDFALL south of Chattogram" if dtl < 1.5 else f"{dtl:.0f} h after landfall · over land"))
    c_v.set_text(f"{p['msw_kt']:.0f} kt  ({p['msw_kt'] * KT:.0f} m/s)")
    c_g.set_text(gname.split(" (")[1].rstrip(")") + "  ·  " + ssn); c_g.set_color(TXT)
    c_d.set_text(f"{km((p['lon'], p['lat']), bks):.0f} km")
    c_s.set_text(f"{site_ts['Anwara'][i]:.0f} / {site_ts['Banshkhali'][i]:.0f} m/s")
    for k in lines: lines[k].set_data(tt[: i + 1], site_ts[k][: i + 1])
    cursor.set_xdata([tt[i], tt[i]])
    fig.savefig(f"{OUT}/frames/f{i:04d}.png", dpi=120, facecolor=BG)
    if abs(dtl) < 0.2:
        fig.savefig(f"output/anim_light/{STORM}_landfall_still.png", dpi=200, facecolor=BG)
        landfall_frame = i
fig.savefig(f"output/anim_light/{STORM}_final_swath_still.png", dpi=200, facecolor=BG)

# hold the last frame for 2 s, then encode
# insert a 1.5 s pause at landfall by renumbering frames
import glob
fr = sorted(glob.glob(f"{OUT}/frames/f*.png"))
seq = fr[: landfall_frame + 1] + [fr[landfall_frame]] * int(FPS * 1.5) + fr[landfall_frame + 1:]
os.makedirs(f"{OUT}/seq", exist_ok=True)
for k, f in enumerate(seq): shutil.copy(f, f"{OUT}/seq/s{k:04d}.png")
n2 = len(seq)
last = f"{OUT}/seq/s{n2 - 1:04d}.png"
for k in range(FPS * 2):
    shutil.copy(last, f"{OUT}/seq/s{n2 + k:04d}.png")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{OUT}/seq/s%04d.png",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-vf", "scale=1920:1080:flags=lanczos", f"output/anim_light/{STORM}_wind.mp4"], check=True)
print(STORM, n, "frames ->", f"output/anim_light/{STORM}_wind.mp4")
