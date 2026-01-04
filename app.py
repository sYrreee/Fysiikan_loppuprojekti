import io
import math
import numpy as np
import pandas as pd
import streamlit as st

from scipy import signal
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

import folium
from streamlit_folium import st_folium


# ----------------------------
# Helpers: robust CSV reading
# ----------------------------
def read_phyphox_csv(file_like) -> pd.DataFrame:
    """
    Tries to read a Phyphox CSV that may use comma/semicolon separators and different decimal formats.
    """
    if isinstance(file_like, (str, bytes)):
        # path or raw bytes
        df = pd.read_csv(file_like, engine="python")
        return df

    # UploadedFile -> bytes
    raw = file_like.read()
    # Reset pointer for potential re-reads (Streamlit)
    if hasattr(file_like, "seek"):
        file_like.seek(0)

    # Try common separators
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, engine="python")
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass

    # Last resort
    return pd.read_csv(io.BytesIO(raw), engine="python")


def pick_time_column(df: pd.DataFrame):
    # Common Phyphox names: "time", "Time (s)", "t", etc.
    candidates = [c for c in df.columns if "time" in c.lower() or c.lower() in ["t", "timestamp"]]
    if candidates:
        return candidates[0]
    return df.columns[0]


def numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(how="all")
    return out


# ----------------------------
# Signal processing + metrics
# ----------------------------
def resample_uniform(t, x, fs_target):
    t = np.asarray(t)
    x = np.asarray(x)
    # ensure sorted
    idx = np.argsort(t)
    t = t[idx]
    x = x[idx]
    t0, t1 = t[0], t[-1]
    if t1 <= t0:
        return None, None

    dt = 1.0 / fs_target
    t_u = np.arange(t0, t1, dt)
    x_u = np.interp(t_u, t, x)
    return t_u, x_u


def butter_bandpass(x, fs, f_lo, f_hi, order=4):
    nyq = 0.5 * fs
    lo = max(1e-6, f_lo / nyq)
    hi = min(0.999999, f_hi / nyq)
    b, a = signal.butter(order, [lo, hi], btype="bandpass")
    return signal.filtfilt(b, a, x)


def step_count_peaks(t, x_filt, fs, min_step_hz=1.0, max_step_hz=4.0, prominence=0.2):
    """
    Count steps from filtered signal using peak finding.
    We enforce a minimum distance between peaks based on max_step_hz.
    """
    # distance in samples: at most step frequency -> min period
    min_dist = int(fs / max_step_hz)  # e.g. 50 Hz / 4 Hz ~ 12 samples
    if min_dist < 1:
        min_dist = 1

    peaks, props = find_peaks(x_filt, distance=min_dist, prominence=prominence)
    return len(peaks), peaks, props


def step_count_fft(x_u, fs, fmin=0.8, fmax=4.5):
    """
    Estimate step frequency from PSD peak in [fmin, fmax], then steps = f_step * duration.
    """
    f, pxx = signal.welch(x_u, fs=fs, nperseg=min(2048, len(x_u)))
    mask = (f >= fmin) & (f <= fmax)
    if mask.sum() < 3:
        return None, f, pxx, None
    f_band = f[mask]
    p_band = pxx[mask]
    f_step = f_band[np.argmax(p_band)]
    return f_step, f, pxx, f_step


def haversine_m(lat1, lon1, lat2, lon2):
    # Earth radius meters
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dl/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))


def gps_distance_and_speed(df_loc, time_col, lat_col, lon_col):
    df = df_loc[[time_col, lat_col, lon_col]].dropna().copy()
    df = df.sort_values(time_col)
    t = df[time_col].to_numpy()
    lat = df[lat_col].to_numpy()
    lon = df[lon_col].to_numpy()

    if len(df) < 2:
        return 0.0, 0.0, df

    # incremental distances
    d = np.zeros(len(df))
    for i in range(1, len(df)):
        d[i] = haversine_m(lat[i-1], lon[i-1], lat[i], lon[i])

    dist_total = float(np.nansum(d))
    duration = float(t[-1] - t[0]) if t[-1] > t[0] else np.nan
    v_avg = dist_total / duration if duration and duration > 0 else 0.0

    df["segment_distance_m"] = d
    df["cum_distance_m"] = np.cumsum(d)
    return dist_total, v_avg, df


def choose_best_accel_component(df_acc, time_col, cols):
    """
    Choose component with strongest periodic content in plausible step band (0.8..4.5 Hz),
    based on Welch PSD peak power ratio.
    """
    t = df_acc[time_col].to_numpy()
    scores = {}
    for c in cols:
        x = df_acc[c].to_numpy()
        # estimate sampling rate
        dt = np.nanmedian(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            continue
        fs = 1.0 / dt

        # detrend
        x0 = signal.detrend(np.nan_to_num(x, nan=np.nanmedian(x)))
        f, pxx = signal.welch(x0, fs=fs, nperseg=min(2048, len(x0)))
        band = (f >= 0.8) & (f <= 4.5)
        if band.sum() < 3:
            continue
        peak = np.max(pxx[band])
        total = np.max(pxx) + 1e-12
        scores[c] = peak / total

    if not scores:
        return cols[0]
    return max(scores, key=scores.get)


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="GPS + Kiihtyvyys analyysi (Phyphox)", layout="wide")

st.title("GPS- ja kiihtyvyysdatan analyysi (Phyphox)")
st.write(
    "Lataa tai valitse Phyphoxin tuottamat **Accelerometer.csv** (Linear Acceleration) ja **Location.csv**. "
    "Sovellus laskee askelmäärän kahdella menetelmällä, keskinopeuden, matkan ja askelpituuden sekä piirtää vaaditut kuvaajat."
)

with st.sidebar:
    st.header("Data")
    mode = st.radio("Datan lähde", ["Lataa tiedostot", "Lue paikallisista tiedostoista (Accelerometer.csv, Location.csv)"])

    acc_file = None
    loc_file = None

    if mode == "Lataa tiedostot":
        acc_file = st.file_uploader("Accelerometer.csv (Linear Acceleration)", type=["csv"])
        loc_file = st.file_uploader("Location.csv", type=["csv"])
    else:
        acc_file = "Accelerometer.csv"
        loc_file = "Location.csv"

    st.header("Esikäsittely")
    trim_start_s = st.number_input("Leikkaa alusta pois (s)", min_value=0.0, value=0.0, step=1.0)
    trim_end_s = st.number_input("Leikkaa lopusta pois (s)", min_value=0.0, value=0.0, step=1.0)

    st.header("Kiihtyvyys: suodatus ja askelhuiput")
    f_lo = st.slider("Alarajataajuus (Hz)", 0.1, 3.0, 0.7, 0.1)
    f_hi = st.slider("Ylärajataajuus (Hz)", 3.0, 10.0, 5.0, 0.1)
    prominence = st.slider("Huipun prominence (herkkyys)", 0.01, 2.0, 0.25, 0.01)

    st.header("Fourier/PSD")
    fmin = st.slider("Askeltaajuusalue min (Hz)", 0.3, 2.0, 0.8, 0.1)
    fmax = st.slider("Askeltaajuusalue max (Hz)", 2.0, 6.0, 4.5, 0.1)

if not acc_file or not loc_file:
    st.info("Lataa molemmat tiedostot jatkaaksesi.")
    st.stop()

# Read data
df_acc = numeric_df(read_phyphox_csv(acc_file))
df_loc = numeric_df(read_phyphox_csv(loc_file))

# Identify columns
t_acc_col = pick_time_column(df_acc)
t_loc_col = pick_time_column(df_loc)

# Accel component columns: try typical names; otherwise pick numeric columns excluding time
acc_candidates = [c for c in df_acc.columns if c != t_acc_col]
# Try only columns that look like acceleration axes
axis_like = [c for c in acc_candidates if any(k in c.lower() for k in ["x", "y", "z"]) or "acc" in c.lower()]
acc_cols = axis_like if len(axis_like) >= 2 else acc_candidates

# Location columns: attempt common names
def find_col(df, keys):
    for k in keys:
        for c in df.columns:
            if k in c.lower():
                return c
    return None

lat_col = find_col(df_loc, ["lat"])
lon_col = find_col(df_loc, ["lon", "lng"])
if lat_col is None or lon_col is None:
    # Fall back: try columns 1 and 2 after time
    cols = [c for c in df_loc.columns if c != t_loc_col]
    if len(cols) >= 2:
        lat_col, lon_col = cols[0], cols[1]

# Trim by time
def trim_by_time(df, tcol, trim_start, trim_end):
    df2 = df[[c for c in df.columns]].dropna(subset=[tcol]).copy()
    df2 = df2.sort_values(tcol)
    t = df2[tcol].to_numpy()
    if len(t) < 2:
        return df2
    t0, t1 = t[0], t[-1]
    a = t0 + trim_start
    b = t1 - trim_end
    return df2[(df2[tcol] >= a) & (df2[tcol] <= b)].copy()

df_acc_t = trim_by_time(df_acc, t_acc_col, trim_start_s, trim_end_s)
df_loc_t = trim_by_time(df_loc, t_loc_col, trim_start_s, trim_end_s)

# Choose best component automatically, but allow override
auto_comp = choose_best_accel_component(df_acc_t.dropna(subset=[t_acc_col] + acc_cols), t_acc_col, acc_cols)

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Asetukset ja valinnat")
    comp = st.selectbox("Analysoitava kiihtyvyyskomponentti", options=acc_cols, index=acc_cols.index(auto_comp) if auto_comp in acc_cols else 0)
    st.caption(f"Automaattinen ehdotus: **{auto_comp}**")

# Prepare accel signal
acc_clean = df_acc_t[[t_acc_col, comp]].dropna().sort_values(t_acc_col)
t_acc = acc_clean[t_acc_col].to_numpy()
x_acc = acc_clean[comp].to_numpy()

dt_med = np.nanmedian(np.diff(t_acc)) if len(t_acc) > 2 else np.nan
fs_est = 1.0 / dt_med if np.isfinite(dt_med) and dt_med > 0 else np.nan

if not np.isfinite(fs_est):
    st.error("Kiihtyvyysdatan aikaleimoista ei saada järkevää näytteenottotaajuutta. Tarkista CSV.")
    st.stop()

# Filter accel
x_detr = signal.detrend(np.nan_to_num(x_acc, nan=np.nanmedian(x_acc)))
try:
    x_filt = butter_bandpass(x_detr, fs_est, f_lo, f_hi, order=4)
except Exception as e:
    st.error(f"Suodatus epäonnistui (tarkista taajuusrajat): {e}")
    st.stop()

# Step count by peaks
steps_peaks, peaks_idx, _ = step_count_peaks(t_acc, x_filt, fs_est, min_step_hz=fmin, max_step_hz=fmax, prominence=prominence)

# Step count by FFT/PSD (resample uniformly first)
fs_target = float(np.clip(fs_est, 20, 200))
t_u, x_u = resample_uniform(t_acc, x_detr, fs_target)
if t_u is None:
    st.error("Uudelleennäytteistys epäonnistui.")
    st.stop()

# Apply same bandpass on resampled for cleaner PSD if desired
x_u_f = butter_bandpass(x_u, fs_target, f_lo, f_hi, order=4)
f_step, f_psd, pxx, f_step2 = step_count_fft(x_u_f, fs_target, fmin=fmin, fmax=fmax)

duration_s = float(t_acc[-1] - t_acc[0]) if len(t_acc) > 1 else 0.0
steps_fft = int(round(f_step * duration_s)) if f_step is not None and np.isfinite(f_step) else None

# GPS metrics
if lat_col is None or lon_col is None:
    st.warning("Location.csv: lat/lon-sarakkeita ei löydy luotettavasti, karttaa ja matkaa ei voida laskea.")
    dist_m, v_avg, loc_proc = 0.0, 0.0, df_loc_t.copy()
else:
    dist_m, v_avg, loc_proc = gps_distance_and_speed(df_loc_t, t_loc_col, lat_col, lon_col)

dist_km = dist_m / 1000.0
v_avg_kmh = v_avg * 3.6
step_len_m = (dist_m / steps_peaks) if steps_peaks > 0 else np.nan

# ----------------------------
# Numeric results (as required)
# ----------------------------
with col2:
    st.subheader("Tulokset (numerot)")
    mcol1, mcol2, mcol3 = st.columns(3)
    mcol1.metric("Askelmäärä (suodatettu + huiput)", f"{steps_peaks:d}")
    mcol1.metric("Keskinopeus (GPS)", f"{v_avg_kmh:.2f} km/h")
    mcol2.metric("Kuljettu matka (GPS)", f"{dist_m:.0f} m")
    mcol2.metric("Askelpituus (matka / askeleet)", f"{step_len_m:.3f} m" if np.isfinite(step_len_m) else "—")
    if steps_fft is None:
        mcol3.metric("Askelmäärä (Fourier/PSD)", "—")
        mcol3.metric("Askeltaajuus (PSD-huippu)", "—")
    else:
        mcol3.metric("Askelmäärä (Fourier/PSD)", f"{steps_fft:d}")
        mcol3.metric("Askeltaajuus (PSD-huippu)", f"{f_step:.2f} Hz")

st.divider()

# ----------------------------
# Plot 1: Filtered acceleration used for step count
# ----------------------------
st.subheader("1) Suodatettu kiihtyvyysdata (askelmäärän määritys)")
fig1 = plt.figure()
plt.plot(t_acc, x_filt, linewidth=1.0)
if len(peaks_idx) > 0:
    plt.scatter(t_acc[peaks_idx], x_filt[peaks_idx], s=10)
plt.xlabel("Aika (s)")
plt.ylabel(f"{comp} (suodatettu)")
plt.title("Suodatettu kiihtyvyys ja tunnistetut huiput")
plt.tight_layout()
st.pyplot(fig1)

# ----------------------------
# Plot 2: PSD of selected component
# ----------------------------
st.subheader("2) Valitun kiihtyvyyskomponentin tehospektritiheys (PSD)")
fig2 = plt.figure()
plt.semilogy(f_psd, pxx + 1e-18)
plt.axvspan(fmin, fmax, alpha=0.2)
if f_step is not None and np.isfinite(f_step):
    plt.axvline(f_step, linestyle="--")
plt.xlabel("Taajuus (Hz)")
plt.ylabel("PSD")
plt.title(f"Welch-PSD: {comp} (suodatettu)")
plt.tight_layout()
st.pyplot(fig2)

# ----------------------------
# Plot 3: Route map
# ----------------------------
st.subheader("3) Reitti kartalla (GPS)")

if lat_col is None or lon_col is None or loc_proc[[lat_col, lon_col]].dropna().shape[0] < 2:
    st.info("Karttaa ei voida piirtää (puuttuvat tai riittämättömät lat/lon-havainnot).")
else:
    loc_ok = loc_proc[[lat_col, lon_col]].dropna()
    pts = loc_ok[[lat_col, lon_col]].to_numpy().tolist()
    lat0, lon0 = pts[0]
    m = folium.Map(location=[lat0, lon0], zoom_start=16, control_scale=True)
    folium.PolyLine(pts, weight=4).add_to(m)
    folium.Marker(pts[0], tooltip="Start").add_to(m)
    folium.Marker(pts[-1], tooltip="End").add_to(m)
    st_folium(m, width=900, height=520)

st.divider()
st.caption(
    "Vinkki: jos mittauksen alussa odotit GPS-signaalia paikallasi, lisää sivupalkista alun leikkaus (s), "
    "jotta askel- ja GPS-metriikat vastaavat liikkeellä oloa. Suodatuksen ja prominence-arvon säätö voi olla tarpeen mittauksesi mukaan."
)
