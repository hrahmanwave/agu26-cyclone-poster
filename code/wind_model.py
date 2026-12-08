"""Parametric 10-m wind field (Holland 1980) driven by IMD best-track values.

This is a MODELLED field, not an observation or reanalysis:
  * Vmax  = IMD maximum sustained surface wind (3-min, kt -> m/s)
  * dp    = IMD pressure drop (hPa)
  * Rmax  = Willoughby, Darling & Rahn (2006): 46.4 * exp(-0.0155 Vmax + 0.0169 |lat|) km
  * B     = rho * e * Vmax^2 / dp   (Holland 1980), limited to 1.0-2.5
  * inflow angle 20 deg; asymmetry = 0.55 x storm translation vector (removed from Vmax first)
Replace with ERA5 or your Delft3D spiderweb winds if you have them (see fig_era5_wind.py).
"""
import numpy as np
import pandas as pd

KT = 0.514444
RHO = 1.15
OMEGA = 7.292e-5


def rmax_km(vmax_ms, lat):
    return 46.4 * np.exp(-0.0155 * vmax_ms + 0.0169 * abs(lat))


def holland_field(LON, LAT, clon, clat, vmax_ms, dp_hpa, ut=0.0, vt=0.0):
    """Return (u, v, speed) in m/s on the LON/LAT grid for one storm position."""
    # IMD Vmax already includes storm motion: take the motion part out of the symmetric vortex
    vmax_ms = max(vmax_ms - 0.55 * np.hypot(ut, vt), 0.5 * vmax_ms)
    dp = max(dp_hpa, 1.0) * 100.0
    rm = rmax_km(vmax_ms, clat) * 1000.0
    B = np.clip(RHO * np.e * vmax_ms ** 2 / dp, 1.0, 2.5)
    dx = (LON - clon) * 111.32e3 * np.cos(np.radians(clat))
    dy = (LAT - clat) * 110.57e3
    r = np.maximum(np.hypot(dx, dy), 1.0)
    f = 2 * OMEGA * np.sin(np.radians(clat))
    a = (rm / r) ** B
    V = np.sqrt((B / RHO) * a * dp * np.exp(-a) + (r * f / 2) ** 2) - r * f / 2
    ang = np.radians(20.0)
    tx, ty = -dy / r, dx / r              # counter-clockwise tangent (N hemisphere)
    ix, iy = -dx / r, -dy / r             # inward
    u = V * (np.cos(ang) * tx + np.sin(ang) * ix) + 0.55 * ut
    v = V * (np.cos(ang) * ty + np.sin(ang) * iy) + 0.55 * vt
    return u, v, np.hypot(u, v)


def hourly_track(g):
    """Interpolate one storm's 3/6-hourly IMD track to hourly, with translation speed."""
    g = g.dropna(subset=["msw_kt", "dp_hpa"]).copy()
    g["t"] = pd.to_datetime(g["datetime_utc"])
    g = g.set_index("t")[["lat", "lon", "msw_kt", "dp_hpa"]].astype(float)
    h = g.resample("1h").mean().interpolate("time")
    lat, lon = h["lat"].values, h["lon"].values
    ut = np.gradient(lon) * 111.32e3 * np.cos(np.radians(lat)) / 3600.0
    vt = np.gradient(lat) * 110.57e3 / 3600.0
    h["ut"], h["vt"] = ut, vt
    return h


def swath(LON, LAT, tracks):
    """Maximum modelled 10-m wind speed (m/s) over all hourly positions of the given tracks."""
    vmax = np.zeros_like(LON)
    for _, g in tracks.groupby("storm"):
        for _, p in hourly_track(g).iterrows():
            _, _, s = holland_field(LON, LAT, p["lon"], p["lat"], p["msw_kt"] * KT, p["dp_hpa"], p["ut"], p["vt"])
            np.maximum(vmax, s, out=vmax)
    return vmax
