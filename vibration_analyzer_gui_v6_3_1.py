"""
Scientific Vibration Analyzer v6.3.1
================================
Arduino Nano 33 BLE Sense Rev2 + BMI270

Core correction in v6.3
---------------------
Firmware v6.3 uses direct paired BMI270 reads (no FIFO) and sends:

    D,index,capture_us,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps

Because the working v6.3 stream captures at ~184 Hz while the BMI270 ODR is
~199.68 Hz, Python MUST NOT force the FFT clock to 199.68 Hz.

The GUI therefore:
1. uses `capture_us` as the effective acquisition clock,
2. estimates the actual capture sampling frequency by linear fit,
3. quantifies timing jitter and rate error,
4. uniformly resamples the calibrated signals,
5. performs FFT/PSD only on that uniform effective-acquisition grid.

The BMI270 ODR readback is retained as a hardware configuration diagnostic.

Scientific safeguards
---------------------
- BMI270 ODR is read back from firmware (~199.68 Hz for nominal 200 Hz).
- Effective capture Fs is measured from Arduino `capture_us` timestamps.
- Sample-index continuity is checked before spectral analysis.
- Nonuniform capture samples are resampled onto a uniform grid before FFT/PSD.
- Original captured data and the uniformly resampled analysis data are both preserved.
- Lower analysis rates use zero-phase anti-alias filtering before decimation.
- FFT/PSD never use the nonlinear time-domain vector magnitude.
- Vector spectrum = sqrt(Ax^2 + Ay^2 + Az^2)
- Vector PSD = PSDx + PSDy + PSDz
- SNR/prominence/separation-gated peaks
- Stationary validation is unfiltered
- Correct gyro bias subtraction
- Report exports raw + processed data, metrics, peaks, configuration and figures
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports
from scipy import signal, stats

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

G0 = 9.80665
DEFAULT_SENSOR_FS = 199.68
BAUD = 460800


# -----------------------------------------------------------------------------
# DSP helpers
# -----------------------------------------------------------------------------
def one_sided_amplitude(x: np.ndarray, fs: float):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8:
        return np.array([]), np.array([])

    x = x - np.mean(x)
    w = signal.windows.hann(n, sym=False)
    coherent_gain = np.mean(w)

    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(n, d=1.0 / fs)

    A = np.abs(X) / (n * coherent_gain)
    if n % 2 == 0:
        if len(A) > 2:
            A[1:-1] *= 2.0
    else:
        if len(A) > 1:
            A[1:] *= 2.0
    return f, A


def local_snr_db(f, a, idx, half_band_hz=5.0, exclusion_hz=0.75):
    fp = float(f[idx])
    mask = (np.abs(f - fp) <= half_band_hz) & (np.abs(f - fp) >= exclusion_hz)
    local = np.asarray(a[mask], dtype=float)
    local = local[np.isfinite(local)]
    if len(local) < 5:
        positive = np.asarray(a)[np.asarray(a) > 0]
        floor = float(np.median(positive)) if len(positive) else 1e-12
    else:
        floor = float(np.median(local))
    floor = max(floor, 1e-12)
    snr = 20.0 * np.log10(max(float(a[idx]), 1e-12) / floor)
    return float(snr), floor


def detect_peaks(f, a, min_freq, prominence_pct, spacing_hz,
                 min_snr_db, local_band_hz, max_peaks, amplitude_floor):
    f = np.asarray(f)
    a = np.asarray(a)
    if len(f) < 5:
        return []

    valid = f >= min_freq
    if np.count_nonzero(valid) < 5:
        return []

    ff = f[valid]
    aa = a[valid]
    df = float(np.median(np.diff(ff)))
    distance_bins = max(1, int(round(spacing_hz / max(df, 1e-12))))
    prominence = max(0.0, prominence_pct / 100.0 * float(np.max(aa)))

    inds, props = signal.find_peaks(
        aa,
        prominence=prominence,
        distance=distance_bins,
        height=max(0.0, amplitude_floor),
    )

    start = int(np.flatnonzero(valid)[0])
    accepted = []
    for j, li in enumerate(inds):
        gi = int(start + li)
        snr_db, floor = local_snr_db(f, a, gi, local_band_hz)
        if snr_db >= min_snr_db:
            accepted.append({
                "frequency_hz": float(f[gi]),
                "amplitude_mps2": float(a[gi]),
                "prominence_mps2": float(props["prominences"][j]),
                "noise_floor_mps2": float(floor),
                "snr_db": float(snr_db),
            })

    accepted.sort(key=lambda p: p["amplitude_mps2"], reverse=True)
    return accepted[:max_peaks]


def butter_zero_phase(x, fs, kind, low, high, order):
    x = np.asarray(x, dtype=float)
    if kind == "None":
        return x.copy()

    ny = fs / 2.0
    if kind == "Low-pass":
        if not 0 < high < ny:
            raise ValueError(f"High cutoff must be between 0 and Nyquist ({ny:.3f} Hz).")
        sos = signal.butter(order, high, btype="lowpass", fs=fs, output="sos")
    elif kind == "High-pass":
        if not 0 < low < ny:
            raise ValueError(f"Low cutoff must be between 0 and Nyquist ({ny:.3f} Hz).")
        sos = signal.butter(order, low, btype="highpass", fs=fs, output="sos")
    elif kind == "Band-pass":
        if not 0 < low < high < ny:
            raise ValueError(f"Require 0 < low < high < Nyquist ({ny:.3f} Hz).")
        sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    else:
        raise ValueError(f"Unknown filter type: {kind}")

    min_len = 3 * (2 * order + 1)
    if len(x) <= min_len:
        raise ValueError("Not enough samples for zero-phase Butterworth filtering.")
    return signal.sosfiltfilt(sos, x)


def anti_alias_decimate(data: dict, fs_raw: float, target_hz: float):
    """
    Integer software decimation from the uniformly resampled effective master stream.
    Uses an 8th-order zero-phase Butterworth LPF at 80% of the new Nyquist.
    """
    ratio = fs_raw / target_hz
    q = int(round(ratio))

    if q <= 1 or target_hz >= fs_raw * 0.95:
        out = {
            "sample_index": np.asarray(data["sample_index"]).copy(),
            "capture_us": np.asarray(data["capture_us"]).copy(),
            "t_sensor": np.asarray(data["t_sensor"]).copy(),
        }
        for k in ("ax", "ay", "az", "gx", "gy", "gz"):
            out[k] = np.asarray(data[k]).copy()
        return out, fs_raw, {"factor": 1, "anti_alias_cutoff_hz": None}

    if abs(ratio - q) > 0.05:
        raise ValueError(
            f"Requested analysis rate {target_hz:g} Hz is not an integer decimation "
            f"of effective capture rate {fs_raw:.3f} Hz."
        )

    fs_new = fs_raw / q
    cutoff = 0.80 * (fs_new / 2.0)
    sos = signal.butter(8, cutoff, btype="lowpass", fs=fs_raw, output="sos")

    out = {
        "sample_index": np.asarray(data["sample_index"])[::q],
        "capture_us": np.asarray(data["capture_us"])[::q],
        "t_sensor": np.arange(len(np.asarray(data["sample_index"])[::q]), dtype=float) / fs_new,
    }

    for k in ("ax", "ay", "az", "gx", "gy", "gz"):
        out[k] = signal.sosfiltfilt(sos, np.asarray(data[k], dtype=float))[::q]

    return out, fs_new, {
        "factor": q,
        "anti_alias_cutoff_hz": cutoff,
    }


def packet_index_quality(indices):
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) < 2:
        return {"gaps": 0, "duplicates": 0, "backward": 0, "missing_samples": 0}
    d = np.diff(idx)
    return {
        "gaps": int(np.sum(d > 1)),
        "duplicates": int(np.sum(d == 0)),
        "backward": int(np.sum(d < 0)),
        "missing_samples": int(np.sum(np.maximum(d - 1, 0))),
    }


def unwrap_uint32_us(values):
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 0:
        return a
    out = a.copy()
    offset = 0.0
    for i in range(1, len(out)):
        current = a[i] + offset
        if current < out[i - 1] - (2**31):
            offset += 2**32
            current = a[i] + offset
        out[i] = current
    return out


def capture_time_quality(capture_us, indices):
    """
    Estimate the effective acquisition clock from v6.3 capture_us timestamps.

    v6.3 performs one direct paired sensor read per accepted sample, so capture_us
    is the closest available observation of when each sample was actually acquired.
    The BMI270 ODR remains a configuration diagnostic, not the FFT time base.
    """
    u = unwrap_uint32_us(capture_us)
    idx = np.asarray(indices, dtype=np.int64)

    if len(u) < 4:
        raise ValueError("Not enough capture timestamps to estimate sampling rate.")

    t = (u - u[0]) / 1e6
    rel_idx = (idx - idx[0]).astype(float)

    # Linear least-squares fit: t = intercept + slope * sample_number.
    # This provides a stable effective Fs estimate without relying on a single interval.
    slope, intercept = np.polyfit(rel_idx, t, 1)
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("Invalid capture-time slope.")

    fs_fit = 1.0 / slope
    fitted_t = intercept + slope * rel_idx
    residual = t - fitted_t

    dt = np.diff(t)
    positive = dt[dt > 0]
    if len(positive) < 2:
        raise ValueError("Invalid capture timestamps.")

    median_dt = float(np.median(positive))
    mean_dt = float(np.mean(positive))
    std_dt = float(np.std(positive, ddof=1)) if len(positive) > 1 else 0.0
    jitter_cv = 100.0 * std_dt / mean_dt if mean_dt > 0 else np.nan
    large_gaps = int(np.sum(positive > 1.5 * median_dt))

    return {
        "effective_fs_hz": float(fs_fit),
        "median_fs_hz": float(1.0 / median_dt),
        "mean_dt_ms": mean_dt * 1000.0,
        "median_dt_ms": median_dt * 1000.0,
        "std_dt_ms": std_dt * 1000.0,
        "jitter_cv_percent": float(jitter_cv),
        "min_dt_ms": float(np.min(positive) * 1000.0),
        "max_dt_ms": float(np.max(positive) * 1000.0),
        "large_gap_count": large_gaps,
        "fit_residual_rms_us": float(np.sqrt(np.mean(residual**2)) * 1e6),
        "capture_time_s": t,
        "fitted_time_s": fitted_t,
    }


def uniform_resample(master):
    """
    Resample calibrated v6.3 capture samples onto a uniform grid using the
    effective sampling frequency estimated from capture_us.

    Linear interpolation is deliberately used: capture jitter is small relative
    to the sample interval, and the method does not introduce spline overshoot.
    """
    q = master["capture_quality"]
    fs = q["effective_fs_hz"]
    t_cap = q["capture_time_s"]

    if len(t_cap) < 8:
        raise ValueError("Not enough samples for resampling.")

    t_uniform = np.arange(len(t_cap), dtype=float) / fs

    # Align the measured capture time to zero before interpolation.
    t0 = t_cap - t_cap[0]

    out = {
        "sample_index": np.asarray(master["sample_index"]).copy(),
        "capture_us": np.asarray(master["capture_us"]).copy(),
        "t_sensor": t_uniform,
    }

    for key in ("ax", "ay", "az", "gx", "gy", "gz"):
        out[key] = np.interp(t_uniform, t0, np.asarray(master[key], dtype=float))

    return out, fs


# -----------------------------------------------------------------------------
# GUI
# -----------------------------------------------------------------------------
class VibrationAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Scientific Vibration Analyzer v6.3.1 — Measured Capture-Time FFT")
        self.root.geometry("1580x930")
        self.root.minsize(1200, 720)

        self.ser = None
        self.rx_thread = None
        self.stop_rx = threading.Event()
        self.rx_queue = queue.Queue()

        # Serial command/write synchronization.
        # IMPORTANT: never call reset_input_buffer() after the reader thread starts.
        # On Windows USB CDC that can abort a pending ReadFile() and cause
        # PermissionError(13, 'The device does not recognize the command').
        self.serial_write_lock = threading.Lock()
        self.reader_error_streak = 0

        # Acquisition/calibration command handshakes.
        self.acquisition_pending = False
        self.calibration_pending = False
        self.index_reset_seen = False
        self.stream_on_seen = False

        self.sensor_acc_fs = DEFAULT_SENSOR_FS
        self.sensor_gyr_fs = DEFAULT_SENSOR_FS
        self.sensor_fs_confirmed = False
        self.firmware_mode = ""
        self.firmware_stats = {}

        self.raw_rows = []
        self.cal_rows = []
        self.acquiring = False
        self.calibrating = False

        self.acc_bias_g = np.zeros(3)
        self.gyr_bias_dps = np.zeros(3)
        self.acc_noise_g = np.zeros(3)
        self.gyr_noise_dps = np.zeros(3)

        self.processed = None
        self.analysis = None

        self._build_ui()
        self.refresh_ports()

        self.root.after(30, self._drain_serial_queue)
        self.root.after(150, self._update_live_plot)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)

        left_holder = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left_holder, weight=0)
        panes.add(right, weight=1)

        c = tk.Canvas(left_holder, width=365, highlightthickness=0)
        sb = ttk.Scrollbar(left_holder, orient="vertical", command=c.yview)
        self.left = ttk.Frame(c)
        self.left.bind("<Configure>", lambda e: c.configure(scrollregion=c.bbox("all")))
        c.create_window((0, 0), window=self.left, anchor="nw", width=350)
        c.configure(yscrollcommand=sb.set)
        c.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.status = tk.StringVar(value="Disconnected")
        ttk.Label(self.left, text="SCIENTIFIC VIBRATION ANALYZER v5",
                  font=("TkDefaultFont", 11, "bold")).pack(fill="x", padx=8, pady=(8, 2))
        ttk.Label(self.left, text="FFT time base = measured capture_us → uniform resampling",
                  wraplength=330).pack(fill="x", padx=8)
        ttk.Label(self.left, textvariable=self.status, wraplength=330).pack(fill="x", padx=8, pady=4)

        # 1 USB
        f = ttk.LabelFrame(self.left, text="1. USB Connection")
        f.pack(fill="x", padx=8, pady=4)
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(f, textvariable=self.port_var, width=28)
        self.port_box.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        ttk.Button(f, text="Refresh", command=self.refresh_ports).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(f, text="Connect / Disconnect", command=self.toggle_connection).grid(
            row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        # 2 Acquisition
        f = ttk.LabelFrame(self.left, text="2. Sensor Acquisition / Analysis")
        f.pack(fill="x", padx=8, pady=4)

        self.sensor_rate_label = tk.StringVar(value="Sensor ODR readback: waiting for Arduino")
        ttk.Label(f, textvariable=self.sensor_rate_label, wraplength=315).grid(
            row=0, column=0, columnspan=2, padx=5, pady=3, sticky="w")

        self.analysis_rate = tk.IntVar(value=200)
        ttk.Label(f, text="Analysis rate mode (nominal)").grid(row=1, column=0, padx=5, pady=3, sticky="w")
        ttk.Combobox(f, textvariable=self.analysis_rate, state="readonly",
                     values=[200, 100, 50, 25], width=12).grid(row=1, column=1, padx=5, sticky="ew")

        self.target_n = tk.IntVar(value=8000)
        ttk.Label(f, text="Raw target samples").grid(row=2, column=0, padx=5, pady=3, sticky="w")
        ttk.Entry(f, textvariable=self.target_n, width=14).grid(row=2, column=1, padx=5, sticky="ew")

        self.live_window = tk.DoubleVar(value=10.0)
        ttk.Label(f, text="Live window (s)").grid(row=3, column=0, padx=5, pady=3, sticky="w")
        ttk.Entry(f, textvariable=self.live_window, width=14).grid(row=3, column=1, padx=5, sticky="ew")

        ttk.Button(f, text="Start Acquisition", command=self.start_acquisition).grid(
            row=4, column=0, padx=5, pady=5, sticky="ew")
        ttk.Button(f, text="Stop", command=self.stop_acquisition).grid(
            row=4, column=1, padx=5, pady=5, sticky="ew")
        ttk.Button(f, text="Clear Current Data", command=self.clear_data).grid(
            row=5, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        # 3 profile
        f = ttk.LabelFrame(self.left, text="3. Measurement Profile")
        f.pack(fill="x", padx=8, pady=4)
        self.profile = tk.StringVar(value="Stationary baseline diagnostic")
        ttk.Combobox(
            f, textvariable=self.profile, state="readonly",
            values=[
                "Stationary baseline diagnostic",
                "Publication / general vibration",
                "Low-frequency structural vibration",
                "Custom",
            ],
        ).pack(fill="x", padx=5, pady=4)
        ttk.Button(f, text="Apply Recommended Profile", command=self.apply_profile).pack(
            fill="x", padx=5, pady=4)

        # 4 calibration
        f = ttk.LabelFrame(self.left, text="4. Calibration and Offset")
        f.pack(fill="x", padx=8, pady=4)
        self.cal_n = tk.IntVar(value=2000)
        ttk.Label(f, text="Calibration samples").grid(row=0, column=0, padx=5, pady=3, sticky="w")
        ttk.Entry(f, textvariable=self.cal_n, width=14).grid(row=0, column=1, padx=5, sticky="ew")
        ttk.Button(f, text="Calibrate While Stationary", command=self.start_calibration).grid(
            row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        self.bias_vars = [tk.DoubleVar(value=0.0) for _ in range(6)]
        labels = [
            "Accel X offset (g)", "Accel Y offset (g)", "Accel Z offset (g)",
            "Gyro X offset (°/s)", "Gyro Y offset (°/s)", "Gyro Z offset (°/s)",
        ]
        for i, (label, var) in enumerate(zip(labels, self.bias_vars), start=2):
            ttk.Label(f, text=label).grid(row=i, column=0, padx=5, pady=2, sticky="w")
            ttk.Entry(f, textvariable=var, width=17).grid(row=i, column=1, padx=5, sticky="ew")

        ttk.Button(f, text="Apply", command=self.apply_bias).grid(row=8, column=0, padx=5, pady=5, sticky="ew")
        ttk.Button(f, text="Save", command=self.save_calibration).grid(row=8, column=1, padx=5, pady=5, sticky="ew")
        ttk.Button(f, text="Load", command=self.load_calibration).grid(row=9, column=0, columnspan=2,
                                                                       padx=5, pady=5, sticky="ew")

        # 5 filter
        f = ttk.LabelFrame(self.left, text="5. Noise Reduction / Analysis Filter")
        f.pack(fill="x", padx=8, pady=4)
        self.filter_kind = tk.StringVar(value="None")
        self.low_cut = tk.DoubleVar(value=1.0)
        self.high_cut = tk.DoubleVar(value=80.0)
        self.filter_order = tk.IntVar(value=4)
        self.remove_dc = tk.BooleanVar(value=False)

        ttk.Label(f, text="Filter").grid(row=0, column=0, padx=5, pady=2, sticky="w")
        ttk.Combobox(f, textvariable=self.filter_kind, state="readonly",
                     values=["None", "Low-pass", "High-pass", "Band-pass"]).grid(
                         row=0, column=1, padx=5, sticky="ew")
        for r, (lab, var) in enumerate([
            ("Low cutoff (Hz)", self.low_cut),
            ("High cutoff (Hz)", self.high_cut),
            ("Butterworth order", self.filter_order),
        ], start=1):
            ttk.Label(f, text=lab).grid(row=r, column=0, padx=5, pady=2, sticky="w")
            ttk.Entry(f, textvariable=var).grid(row=r, column=1, padx=5, sticky="ew")

        ttk.Checkbutton(f, text="Remove residual DC offset", variable=self.remove_dc).grid(
            row=4, column=0, columnspan=2, padx=5, pady=2, sticky="w")
        ttk.Button(f, text="Reprocess Current Data", command=self.process_current).grid(
            row=5, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        # 6 FFT criteria
        f = ttk.LabelFrame(self.left, text="6. Research FFT Peak Criteria")
        f.pack(fill="x", padx=8, pady=4)
        self.min_freq = tk.DoubleVar(value=1.0)
        self.prominence = tk.DoubleVar(value=8.0)
        self.peak_spacing = tk.DoubleVar(value=1.0)
        self.min_snr = tk.DoubleVar(value=15.0)
        self.local_band = tk.DoubleVar(value=5.0)
        self.max_peaks = tk.IntVar(value=5)
        self.amp_floor = tk.DoubleVar(value=0.0)

        items = [
            ("Analysis min frequency (Hz)", self.min_freq),
            ("Peak prominence (% max)", self.prominence),
            ("Minimum peak spacing (Hz)", self.peak_spacing),
            ("Minimum local SNR (dB)", self.min_snr),
            ("Local noise band (Hz)", self.local_band),
            ("Maximum peaks / trace", self.max_peaks),
            ("Manual amplitude floor", self.amp_floor),
        ]
        for r, (lab, var) in enumerate(items):
            ttk.Label(f, text=lab).grid(row=r, column=0, padx=5, pady=2, sticky="w")
            ttk.Entry(f, textvariable=var).grid(row=r, column=1, padx=5, sticky="ew")
        ttk.Button(f, text="Update FFT / Validate", command=self.process_current).grid(
            row=7, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        # 7 validation / report
        f = ttk.LabelFrame(self.left, text="7. Validation / Export")
        f.pack(fill="x", padx=8, pady=4)
        ttk.Button(f, text="Stationary Validation", command=self.stationary_validation).pack(
            fill="x", padx=5, pady=3)
        ttk.Button(f, text="Generate Complete Report", command=self.generate_report).pack(
            fill="x", padx=5, pady=3)

        # Right tabs
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        self.live_tab = ttk.Frame(self.tabs)
        self.spec_tab = ttk.Frame(self.tabs)
        self.diag_tab = ttk.Frame(self.tabs)
        self.data_tab = ttk.Frame(self.tabs)
        self.log_tab = ttk.Frame(self.tabs)

        self.tabs.add(self.live_tab, text="Real-Time Signals")
        self.tabs.add(self.spec_tab, text="FFT / PSD")
        self.tabs.add(self.diag_tab, text="Time-Base / Capture Diagnostics")
        self.tabs.add(self.data_tab, text="Metrics / Peaks")
        self.tabs.add(self.log_tab, text="Log")

        self.live_fig = Figure(figsize=(10, 7), dpi=100)
        self.ax_acc = self.live_fig.add_subplot(211)
        self.ax_gyr = self.live_fig.add_subplot(212)
        self.live_canvas = FigureCanvasTkAgg(self.live_fig, master=self.live_tab)
        self.live_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.spec_fig = Figure(figsize=(10, 7), dpi=100)
        self.ax_fft = self.spec_fig.add_subplot(211)
        self.ax_psd = self.spec_fig.add_subplot(212)
        self.spec_canvas = FigureCanvasTkAgg(self.spec_fig, master=self.spec_tab)
        self.spec_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.diag_fig = Figure(figsize=(10, 7), dpi=100)
        self.ax_index = self.diag_fig.add_subplot(211)
        self.ax_usb = self.diag_fig.add_subplot(212)
        self.diag_canvas = FigureCanvasTkAgg(self.diag_fig, master=self.diag_tab)
        self.diag_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.data_text = tk.Text(self.data_tab, wrap="none")
        self.data_text.pack(fill="both", expand=True)

        self.log_text = tk.Text(self.log_tab, wrap="word")
        self.log_text.pack(fill="both", expand=True)

        self.apply_profile()

    # ------------------------------------------------------------------
    # Serial
    # ------------------------------------------------------------------
    def log(self, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{stamp}] {text}\n")
        self.log_text.see("end")

    def refresh_ports(self):
        ports = list(serial.tools.list_ports.comports())
        values = [f"{p.device} — {p.description}" for p in ports]
        self.port_box["values"] = values
        if values and not self.port_var.get():
            self.port_var.set(values[0])

    def selected_device(self):
        return self.port_var.get().split(" — ")[0].strip()

    def toggle_connection(self):
        if self.ser and self.ser.is_open:
            self.disconnect()
        else:
            self.connect()

    def _clear_python_rx_queue(self):
        """Clear only Python's queue; never purge the OS serial buffer while reader is active."""
        try:
            while True:
                self.rx_queue.get_nowait()
        except queue.Empty:
            pass

    def _send_command(self, command):
        """Thread-safe serial write. The reader thread owns all reads."""
        if not self.ser or not self.ser.is_open:
            raise serial.SerialException("Serial port is not open.")
        payload = command.encode("ascii") if isinstance(command, str) else command
        if not payload.endswith(b"\n"):
            payload += b"\n"
        with self.serial_write_lock:
            self.ser.write(payload)
            self.ser.flush()

    def connect(self):
        dev = self.selected_device()
        if not dev:
            messagebox.showerror("USB", "Select the Arduino serial device.")
            return
        try:
            # Port is configured before the reader starts. It is safe to clear the
            # input buffer here because no ReadFile() call is active yet.
            self.ser = serial.Serial(
                dev,
                BAUD,
                timeout=0.10,
                write_timeout=1.0,
            )
            time.sleep(2.0)
            self.ser.reset_input_buffer()

            self.stop_rx.clear()
            self.reader_error_streak = 0
            self.rx_thread = threading.Thread(
                target=self._serial_reader,
                name="Nano33BLESerialReader",
                daemon=True,
            )
            self.rx_thread.start()

            self._send_command("PING")
            self._send_command("INFO")

            self.status.set(f"Connected to {dev}")
            self.log(f"Connected to {dev} at {BAUD} baud.")
        except Exception as exc:
            try:
                if self.ser:
                    self.ser.close()
            except Exception:
                pass
            self.ser = None
            messagebox.showerror("Connection error", str(exc))

    def disconnect(self):
        self.acquiring = False
        self.calibrating = False
        self.acquisition_pending = False
        self.calibration_pending = False
        self.stop_rx.set()

        try:
            if self.ser and self.ser.is_open:
                try:
                    self._send_command("STOP")
                except Exception:
                    pass
                self.ser.close()
        except Exception:
            pass

        self.ser = None
        self.status.set("Disconnected")
        self.log("Disconnected.")

    def _serial_reader(self):
        """
        Background thread owns ALL serial reads.

        Windows note:
        PySerial uses ReadFile(). Calling reset_input_buffer()/PurgeComm from another
        thread while ReadFile is pending can cause PermissionError 13 / WinError 22.
        v6.3.1 therefore never purges the port after this thread has started.
        """
        while not self.stop_rx.is_set():
            ser_obj = self.ser
            if ser_obj is None or not ser_obj.is_open:
                break

            try:
                raw = ser_obj.readline()
                self.reader_error_streak = 0
                if not raw:
                    continue

                line = raw.decode("utf-8", "replace").strip()
                if line:
                    self.rx_queue.put(line)

            except (PermissionError, OSError, serial.SerialException) as exc:
                if self.stop_rx.is_set():
                    break

                self.reader_error_streak += 1
                self.rx_queue.put(
                    f"#PYWARN,Serial read transient error "
                    f"{self.reader_error_streak}/5: {exc}"
                )

                # A transient Windows CDC error can recover once the driver completes
                # its pending operation. Do not immediately kill the reader thread.
                if self.reader_error_streak < 5 and self.ser and self.ser.is_open:
                    time.sleep(0.10)
                    continue

                self.rx_queue.put(
                    "#PYERR,Serial reader stopped after repeated read errors. "
                    "Disconnect/reconnect the Arduino."
                )
                break

            except Exception as exc:
                if not self.stop_rx.is_set():
                    self.rx_queue.put(f"#PYERR,Unexpected serial reader error: {exc}")
                break

    def _parse_cfg(self, line):
        # #CFG,ACC_ODR_HZ=199.6800,GYR_ODR_HZ=199.6800,...
        try:
            fields = {}
            for token in line.split(",")[1:]:
                if "=" in token:
                    k, v = token.split("=", 1)
                    fields[k.strip()] = v.strip()
            if "ACC_ODR_HZ" in fields:
                self.sensor_acc_fs = float(fields["ACC_ODR_HZ"])
            if "GYR_ODR_HZ" in fields:
                self.sensor_gyr_fs = float(fields["GYR_ODR_HZ"])
            self.firmware_mode = fields.get("MODE", fields.get("FIFO_MODE", ""))

            if abs(self.sensor_acc_fs - self.sensor_gyr_fs) > 0.5:
                self.sensor_fs_confirmed = False
                self.sensor_rate_label.set(
                    f"ODR mismatch: ACC {self.sensor_acc_fs:.4f}, GYR {self.sensor_gyr_fs:.4f} Hz"
                )
            else:
                self.sensor_fs_confirmed = True
                fs = 0.5 * (self.sensor_acc_fs + self.sensor_gyr_fs)
                mode = self.firmware_mode or "unknown"
                self.sensor_rate_label.set(
                    f"Sensor ODR: {fs:.4f} Hz | firmware: {mode}"
                )
            self.log(line)
        except Exception:
            self.log(f"Could not parse sensor ODR: {line}")

    def _drain_serial_queue(self):
        handled = 0
        while handled < 2000:
            try:
                line = self.rx_queue.get_nowait()
            except queue.Empty:
                break
            handled += 1

            if line.startswith("#INDEX,RESET"):
                self.index_reset_seen = True
                self.log(line)
                continue

            if line.startswith("#STREAM,ON"):
                self.stream_on_seen = True

                if self.acquisition_pending:
                    self.acquisition_pending = False
                    self.acquiring = True
                    self.status.set(
                        f"Acquiring v6.3 samples: 0/{self.target_n.get()}"
                    )
                    self.log(
                        "Acquisition handshake complete. Live plotting enabled."
                    )

                if self.calibration_pending:
                    self.calibration_pending = False
                    self.calibrating = True
                    self.status.set(
                        "Calibrating — keep sensor completely stationary."
                    )
                    self.log(
                        f"Calibration handshake complete; collecting "
                        f"{self.cal_n.get()} samples."
                    )

                self.log(line)
                continue

            if line.startswith("#STREAM,OFF"):
                self.log(line)
                continue

            if line.startswith("#PYWARN") or line.startswith("#PYERR"):
                self.log(line)
                if line.startswith("#PYERR"):
                    self.status.set("Serial reader error — reconnect Arduino")
                continue

            if line.startswith("#CFG"):
                self._parse_cfg(line)
                continue

            if line.startswith("#STAT"):
                try:
                    fields = {}
                    for token in line.split(",")[1:]:
                        if "=" in token:
                            k, v = token.split("=", 1)
                            fields[k.strip()] = v.strip()
                    self.firmware_stats.update(fields)
                except Exception:
                    pass
                self.log(line)
                continue

            if line.startswith("D,"):
                p = line.split(",")
                # D,index,capture_us,ax,ay,az,gx,gy,gz
                if len(p) != 9:
                    continue
                try:
                    row = [
                        int(p[1]), int(p[2]),
                        float(p[3]), float(p[4]), float(p[5]),
                        float(p[6]), float(p[7]), float(p[8]),
                    ]
                except Exception:
                    continue

                if self.calibrating:
                    self.cal_rows.append(row)
                    if len(self.cal_rows) >= self.cal_n.get():
                        self.finish_calibration()

                if self.acquiring:
                    self.raw_rows.append(row)
                    if len(self.raw_rows) >= self.target_n.get():
                        self.stop_acquisition(auto=True)
                continue

            self.log(line)

        self.root.after(30, self._drain_serial_queue)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def _require_connection(self):
        if not self.ser or not self.ser.is_open:
            messagebox.showerror("Connection", "Connect the Arduino first.")
            return False

        if self.rx_thread is None or not self.rx_thread.is_alive():
            messagebox.showerror(
                "Serial reader",
                "The background serial reader is not running. "
                "Disconnect and reconnect the Arduino."
            )
            return False

        return True

    def start_calibration(self):
        if not self._require_connection():
            return

        if not self.sensor_fs_confirmed:
            try:
                self._send_command("INFO")
            except Exception:
                pass
            messagebox.showwarning(
                "Sensor ODR",
                "Sensor ODR readback has not yet been confirmed. "
                "Wait for #CFG / INFO and retry."
            )
            return

        # Do not clear the Windows serial driver's input buffer here.
        # The background reader is already active.
        self.calibrating = False
        self.calibration_pending = True
        self.acquisition_pending = False
        self.acquiring = False
        self.cal_rows = []

        self.index_reset_seen = False
        self.stream_on_seen = False

        # Discard only already-parsed Python queue items before the handshake.
        self._clear_python_rx_queue()

        try:
            self._send_command("STOP")
            self._send_command("RESET_INDEX")
            self._send_command("START")
        except Exception as exc:
            self.calibration_pending = False
            messagebox.showerror("Calibration", f"Could not start stream:\n{exc}")
            return

        self.status.set("Preparing stationary calibration stream...")
        self.log(
            "Calibration requested: STOP → RESET_INDEX → START. "
            "Waiting for #STREAM,ON before accepting sensor samples."
        )

    def finish_calibration(self):
        self.calibrating = False
        a = np.asarray(self.cal_rows, dtype=float)
        if len(a) < 10:
            return

        # columns: index, capture_us, ax, ay, az, gx, gy, gz
        self.acc_bias_g = np.mean(a[:, 2:5], axis=0)
        self.gyr_bias_dps = np.mean(a[:, 5:8], axis=0)
        self.acc_noise_g = np.std(a[:, 2:5] - self.acc_bias_g, axis=0, ddof=1)
        self.gyr_noise_dps = np.std(a[:, 5:8] - self.gyr_bias_dps, axis=0, ddof=1)

        for var, val in zip(self.bias_vars, np.r_[self.acc_bias_g, self.gyr_bias_dps]):
            var.set(float(val))

        if not self.acquiring:
            try:
                self._send_command("STOP")
            except Exception:
                pass

        self.status.set("Calibration complete.")
        self.log(f"Accel bias g: {self.acc_bias_g}")
        self.log(f"Gyro bias dps: {self.gyr_bias_dps}")

    def apply_bias(self):
        values = np.array([v.get() for v in self.bias_vars], dtype=float)
        self.acc_bias_g = values[:3]
        self.gyr_bias_dps = values[3:]
        self.log("Calibration fields applied.")

    def save_calibration(self):
        fn = filedialog.asksaveasfilename(defaultextension=".json",
                                          filetypes=[("JSON", "*.json")])
        if not fn:
            return
        obj = {
            "saved": datetime.now().isoformat(),
            "sensor_acc_odr_hz": self.sensor_acc_fs,
            "sensor_gyr_odr_hz": self.sensor_gyr_fs,
            "acc_bias_g": self.acc_bias_g.tolist(),
            "gyro_bias_dps": self.gyr_bias_dps.tolist(),
            "acc_noise_g": self.acc_noise_g.tolist(),
            "gyro_noise_dps": self.gyr_noise_dps.tolist(),
        }
        Path(fn).write_text(json.dumps(obj, indent=2), encoding="utf-8")
        self.log(f"Calibration saved: {fn}")

    def load_calibration(self):
        fn = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not fn:
            return
        obj = json.loads(Path(fn).read_text(encoding="utf-8"))
        self.acc_bias_g = np.asarray(obj["acc_bias_g"], dtype=float)
        self.gyr_bias_dps = np.asarray(obj["gyro_bias_dps"], dtype=float)
        self.acc_noise_g = np.asarray(obj.get("acc_noise_g", [0, 0, 0]), dtype=float)
        self.gyr_noise_dps = np.asarray(obj.get("gyro_noise_dps", [0, 0, 0]), dtype=float)
        for var, val in zip(self.bias_vars, np.r_[self.acc_bias_g, self.gyr_bias_dps]):
            var.set(float(val))
        self.log(f"Calibration loaded: {fn}")

    # ------------------------------------------------------------------
    # Acquisition
    # ------------------------------------------------------------------
    def start_acquisition(self):
        if not self._require_connection():
            return

        if not self.sensor_fs_confirmed:
            try:
                self._send_command("INFO")
            except Exception:
                pass
            messagebox.showerror(
                "Sensor ODR not confirmed",
                "The GUI has not received a valid ACC/GYR ODR readback from the Arduino."
            )
            return

        if self.firmware_mode and "PAIRED_DRDY_MAPPED_NO_FIFO" not in self.firmware_mode:
            if not messagebox.askyesno(
                "Firmware mode warning",
                f"Detected firmware mode: {self.firmware_mode}\n\n"
                "This GUI is designed for Arduino v6.3 "
                "PAIRED_DRDY_MAPPED_NO_FIFO. Continue anyway?"
            ):
                return

        # IMPORTANT:
        # Do NOT call self.ser.reset_input_buffer() here. The serial reader thread
        # is already inside Windows ReadFile(); PurgeComm/reset_input_buffer from
        # this thread can abort that read and produce PermissionError(13).
        self.acquiring = False
        self.acquisition_pending = True
        self.calibrating = False
        self.calibration_pending = False

        self.raw_rows = []
        self.processed = None
        self.analysis = None
        self.firmware_stats = {}

        self.index_reset_seen = False
        self.stream_on_seen = False

        # Clear only messages already copied into Python memory.
        self._clear_python_rx_queue()

        try:
            # Commands are serialized through one write lock. Arduino processes them
            # in order and replies #STREAM,OFF -> #INDEX,RESET -> #STREAM,ON.
            self._send_command("STOP")
            self._send_command("RESET_INDEX")
            self._send_command("START")
        except Exception as exc:
            self.acquisition_pending = False
            messagebox.showerror("Acquisition", f"Could not start acquisition:\n{exc}")
            return

        self.tabs.select(self.live_tab)
        self.status.set("Preparing acquisition stream...")
        self.log(
            "Acquisition requested: STOP → RESET_INDEX → START. "
            "Waiting for #STREAM,ON; no Windows serial-buffer purge is performed."
        )

    def stop_acquisition(self, auto=False):
        if not self.acquiring and not self.acquisition_pending:
            return

        self.acquiring = False
        self.acquisition_pending = False

        try:
            if self.ser and self.ser.is_open:
                self._send_command("STOP")
        except Exception:
            pass
        self.status.set(f"Acquisition stopped: {len(self.raw_rows)} raw samples")
        self.log(f"Acquisition stopped with {len(self.raw_rows)} samples.")
        if len(self.raw_rows) >= 64:
            self.process_current()

    def clear_data(self):
        self.raw_rows = []
        self.processed = None
        self.analysis = None
        self.ax_acc.clear()
        self.ax_gyr.clear()
        self.live_canvas.draw_idle()
        self.ax_fft.clear()
        self.ax_psd.clear()
        self.spec_canvas.draw_idle()
        self.ax_index.clear()
        self.ax_usb.clear()
        self.diag_canvas.draw_idle()
        self.data_text.delete("1.0", "end")
        self.status.set("Current dataset cleared.")

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------
    def apply_profile(self):
        p = self.profile.get()

        if p == "Stationary baseline diagnostic":
            self.analysis_rate.set(200)
            self.target_n.set(8000)
            self.filter_kind.set("None")
            self.low_cut.set(1.0)
            self.high_cut.set(80.0)
            self.filter_order.set(4)
            self.remove_dc.set(False)
            self.min_freq.set(1.0)
            self.prominence.set(8.0)
            self.peak_spacing.set(1.0)
            self.min_snr.set(15.0)
            self.local_band.set(5.0)
            self.max_peaks.set(5)
            self.amp_floor.set(0.0)

        elif p == "Publication / general vibration":
            self.analysis_rate.set(200)
            self.target_n.set(8000)
            self.filter_kind.set("Band-pass")
            self.low_cut.set(1.0)
            self.high_cut.set(70.0)
            self.filter_order.set(4)
            self.remove_dc.set(True)
            self.min_freq.set(5.0)
            self.prominence.set(10.0)
            self.peak_spacing.set(1.0)
            self.min_snr.set(15.0)
            self.local_band.set(5.0)
            self.max_peaks.set(3)
            self.amp_floor.set(0.0)

        elif p == "Low-frequency structural vibration":
            self.analysis_rate.set(100)
            self.target_n.set(8000)
            self.filter_kind.set("Band-pass")
            self.low_cut.set(0.5)
            self.high_cut.set(40.0)
            self.filter_order.set(4)
            self.remove_dc.set(True)
            self.min_freq.set(0.5)
            self.prominence.set(10.0)
            self.peak_spacing.set(0.5)
            self.min_snr.set(15.0)
            self.local_band.set(3.0)
            self.max_peaks.set(3)
            self.amp_floor.set(0.0)

        self.log(f"Profile applied: {p}")

    # ------------------------------------------------------------------
    # Data construction / processing
    # ------------------------------------------------------------------
    @property
    def sensor_odr(self):
        return 0.5 * (self.sensor_acc_fs + self.sensor_gyr_fs)

    def build_calibrated_capture(self):
        """
        Build the calibrated v6.3 capture dataset.

        IMPORTANT:
        - sample index validates packet continuity,
        - capture_us estimates the EFFECTIVE acquisition clock,
        - sensor ODR is a hardware configuration diagnostic.
        """
        if len(self.raw_rows) < 8:
            raise ValueError("Not enough data.")

        a = np.asarray(self.raw_rows, dtype=float)
        idx = a[:, 0].astype(np.int64)
        capture_us = a[:, 1].astype(np.uint64)

        iq = packet_index_quality(idx)
        if iq["duplicates"] or iq["backward"] or iq["missing_samples"]:
            raise ValueError(
                "Invalid sample-index sequence: "
                f"missing={iq['missing_samples']}, duplicates={iq['duplicates']}, "
                f"backward={iq['backward']}. FFT is blocked."
            )

        cq = capture_time_quality(capture_us, idx)

        acc = (a[:, 2:5] - self.acc_bias_g) * G0
        gyr = a[:, 5:8] - self.gyr_bias_dps

        return {
            "sample_index": idx,
            "capture_us": capture_us,
            "ax": acc[:, 0],
            "ay": acc[:, 1],
            "az": acc[:, 2],
            "gx": gyr[:, 0],
            "gy": gyr[:, 1],
            "gz": gyr[:, 2],
            "index_quality": iq,
            "capture_quality": cq,
        }

    def build_uniform_master(self):
        capture = self.build_calibrated_capture()
        uniform, fs_eff = uniform_resample(capture)
        uniform["index_quality"] = capture["index_quality"]
        uniform["capture_quality"] = capture["capture_quality"]
        uniform["sensor_odr_hz"] = self.sensor_odr
        return uniform, fs_eff, capture

    def process_current(self):
        try:
            master, fs_master, capture = self.build_uniform_master()

            target = float(self.analysis_rate.get())
            # UI values are nominal modes. The actual rates follow the measured master Fs.
            if target == 200:
                desired = fs_master
            elif target == 100:
                desired = fs_master / 2.0
            elif target == 50:
                desired = fs_master / 4.0
            elif target == 25:
                desired = fs_master / 8.0
            else:
                desired = target

            proc, fs, dec = anti_alias_decimate(master, fs_master, desired)

            kind = self.filter_kind.get()
            low = float(self.low_cut.get())
            high = float(self.high_cut.get())
            order = int(self.filter_order.get())

            # Guard against using an aggressive publication cutoff too close to Nyquist.
            if kind in ("Low-pass", "Band-pass") and high >= 0.90 * (fs / 2.0):
                raise ValueError(
                    f"High cutoff {high:.2f} Hz is too close to Nyquist {fs/2:.2f} Hz. "
                    f"Use ≤ {0.80*(fs/2):.2f} Hz for a safer scientific margin."
                )

            for k in ("ax", "ay", "az"):
                proc[k] = butter_zero_phase(proc[k], fs, kind, low, high, order)
                if self.remove_dc.get():
                    proc[k] -= np.mean(proc[k])

            if self.remove_dc.get():
                for k in ("gx", "gy", "gz"):
                    proc[k] -= np.mean(proc[k])

            analysis = self.analyze(proc, fs, master, capture, dec)
            self.processed = proc
            self.analysis = analysis

            self.render_spectrum()
            self.render_diagnostics(capture)
            self.render_metrics()

            rate_error = 100.0 * (fs_master - self.sensor_odr) / self.sensor_odr
            self.status.set(
                f"Processed | sensor ODR={self.sensor_odr:.3f} Hz | "
                f"effective capture Fs={fs_master:.3f} Hz ({rate_error:+.2f}%) | "
                f"analysis Fs={fs:.3f} Hz | Nyquist={fs/2:.3f} Hz"
            )
            self.log(self.status.get())
        except Exception as exc:
            messagebox.showerror("Processing blocked", str(exc))
            self.log(traceback.format_exc())

    def analyze(self, d, fs, master, capture, dec):
        f, ax = one_sided_amplitude(d["ax"], fs)
        _, ay = one_sided_amplitude(d["ay"], fs)
        _, az = one_sided_amplitude(d["az"], fs)
        av = np.sqrt(ax**2 + ay**2 + az**2)

        nper = min(1024, len(d["t_sensor"]))
        fw, px = signal.welch(d["ax"], fs=fs, nperseg=nper, detrend="constant")
        _, py = signal.welch(d["ay"], fs=fs, nperseg=nper, detrend="constant")
        _, pz = signal.welch(d["az"], fs=fs, nperseg=nper, detrend="constant")
        pv = px + py + pz

        args = (
            self.min_freq.get(),
            self.prominence.get(),
            self.peak_spacing.get(),
            self.min_snr.get(),
            self.local_band.get(),
            self.max_peaks.get(),
            self.amp_floor.get(),
        )

        peaks = {
            "X": detect_peaks(f, ax, *args),
            "Y": detect_peaks(f, ay, *args),
            "Z": detect_peaks(f, az, *args),
            "Vector": detect_peaks(f, av, *args),
        }

        metrics = []
        for axis, key in (("X", "ax"), ("Y", "ay"), ("Z", "az")):
            x = np.asarray(d[key], dtype=float)
            rms = float(np.sqrt(np.mean(x**2)))
            pk = float(np.max(np.abs(x)))
            metrics.append({
                "axis": axis,
                "mean_mps2": float(np.mean(x)),
                "std_mps2": float(np.std(x, ddof=1)),
                "rms_mps2": rms,
                "peak_abs_mps2": pk,
                "peak_to_peak_mps2": float(np.ptp(x)),
                "crest_factor": pk / rms if rms else np.nan,
                "skewness": float(stats.skew(x, bias=False)),
                "kurtosis_excess": float(stats.kurtosis(x, bias=False)),
            })

        return {
            "sensor_odr_hz": self.sensor_odr,
            "fs_master": master["capture_quality"]["effective_fs_hz"],
            "fs": fs,
            "nyquist_hz": fs / 2.0,
            "f": f,
            "A": {"X": ax, "Y": ay, "Z": az, "Vector": av},
            "fw": fw,
            "P": {"X": px, "Y": py, "Z": pz, "Vector": pv},
            "peaks": peaks,
            "metrics": metrics,
            "decimation": dec,
            "index_quality": capture["index_quality"],
            "capture_quality": capture["capture_quality"],
            "firmware_stats": dict(self.firmware_stats),
        }

    # ------------------------------------------------------------------
    # Live plots
    # ------------------------------------------------------------------
    def _update_live_plot(self):
        if len(self.raw_rows) > 8:
            try:
                d = self.build_calibrated_capture()
                t = d["capture_quality"]["capture_time_s"]
                start = max(0.0, t[-1] - self.live_window.get())
                m = t >= start

                self.ax_acc.clear()
                self.ax_acc.plot(t[m], d["ax"][m], label="X", lw=0.8)
                self.ax_acc.plot(t[m], d["ay"][m], label="Y", lw=0.8)
                self.ax_acc.plot(t[m], d["az"][m], label="Z", lw=0.8)
                eff = d["capture_quality"]["effective_fs_hz"]
                self.ax_acc.set_title(
                    f"Calibrated acceleration — measured capture clock (~{eff:.2f} Hz)"
                )
                self.ax_acc.set_ylabel("Acceleration (m/s²)")
                self.ax_acc.grid(True, alpha=0.3)
                self.ax_acc.legend(ncol=3)

                self.ax_gyr.clear()
                self.ax_gyr.plot(t[m], d["gx"][m], label="X", lw=0.8)
                self.ax_gyr.plot(t[m], d["gy"][m], label="Y", lw=0.8)
                self.ax_gyr.plot(t[m], d["gz"][m], label="Z", lw=0.8)
                means = [np.mean(d[k][m]) for k in ("gx", "gy", "gz")]
                self.ax_gyr.set_title(
                    "Calibrated gyro — residual mean "
                    f"X={means[0]:.3f}, Y={means[1]:.3f}, Z={means[2]:.3f} °/s"
                )
                self.ax_gyr.set_xlabel("Measured capture time (s)")
                self.ax_gyr.set_ylabel("Angular velocity (°/s)")
                self.ax_gyr.grid(True, alpha=0.3)
                self.ax_gyr.legend(ncol=3)

                self.live_fig.tight_layout()
                self.live_canvas.draw_idle()

                if self.acquiring:
                    self.status.set(
                        f"Acquiring: {len(self.raw_rows)}/{self.target_n.get()} | "
                        f"effective capture ~{eff:.2f} Hz | sensor ODR {self.sensor_odr:.2f} Hz"
                    )
            except Exception:
                pass

        self.root.after(150, self._update_live_plot)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render_spectrum(self):
        a = self.analysis
        self.ax_fft.clear()
        self.ax_psd.clear()

        f = a["f"]
        for name in ("X", "Y", "Z"):
            self.ax_fft.plot(f, a["A"][name], label=name, lw=0.9)
        self.ax_fft.plot(f, a["A"]["Vector"], label="Vector Spectrum", lw=1.8)

        self.ax_fft.axvline(
            self.min_freq.get(), ls="--", lw=1,
            label=f"Peak analysis ≥ {self.min_freq.get():g} Hz"
        )

        for p in a["peaks"]["Vector"]:
            self.ax_fft.plot(p["frequency_hz"], p["amplitude_mps2"], "x", ms=8, mew=1.5)
            self.ax_fft.annotate(
                f'{p["frequency_hz"]:.2f} Hz\nSNR {p["snr_db"]:.1f} dB',
                (p["frequency_hz"], p["amplitude_mps2"]),
                xytext=(6, -24), textcoords="offset points", fontsize=8
            )

        self.ax_fft.set_xlim(0, a["nyquist_hz"])
        self.ax_fft.set_title(
            f"One-sided acceleration spectrum — effective Fs={a['fs']:.4f} Hz; "
            f"Nyquist={a['nyquist_hz']:.4f} Hz"
        )
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Amplitude (m/s²)")
        self.ax_fft.grid(True, alpha=0.3)
        self.ax_fft.legend(ncol=3)

        for name in ("X", "Y", "Z"):
            self.ax_psd.semilogy(a["fw"], a["P"][name], label=name, lw=0.9)
        self.ax_psd.semilogy(a["fw"], a["P"]["Vector"],
                             label="Vector PSD (X+Y+Z)", lw=1.8)

        self.ax_psd.set_xlim(0, a["nyquist_hz"])
        self.ax_psd.set_title("Welch PSD — uniformly resampled measured-capture time base")
        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("PSD [(m/s²)²/Hz]")
        self.ax_psd.grid(True, alpha=0.3)
        self.ax_psd.legend(ncol=4)

        self.spec_fig.tight_layout()
        self.spec_canvas.draw_idle()

    def render_diagnostics(self, capture):
        idx = np.asarray(capture["sample_index"])
        cq = capture["capture_quality"]
        t = np.asarray(cq["capture_time_s"])
        fitted = np.asarray(cq["fitted_time_s"])

        self.ax_index.clear()
        relative = idx - idx[0]
        ideal = np.arange(len(idx))
        self.ax_index.plot(ideal, relative - ideal, lw=0.8)
        self.ax_index.axhline(0, ls="--", lw=1)
        self.ax_index.set_title(
            "Sample-index continuity error — must remain zero"
        )
        self.ax_index.set_ylabel("Index error (samples)")
        self.ax_index.grid(True, alpha=0.3)

        self.ax_usb.clear()
        if len(t) > 2:
            dt_ms = np.diff(t) * 1000.0
            self.ax_usb.plot(np.arange(len(dt_ms)), dt_ms, lw=0.7, label="Measured capture interval")
            self.ax_usb.axhline(
                1000.0 / cq["effective_fs_hz"], ls="--", lw=1,
                label=f"Effective mean period ({1000.0/cq['effective_fs_hz']:.3f} ms)"
            )
            self.ax_usb.axhline(
                1000.0 / self.sensor_odr, ls=":", lw=1,
                label=f"Sensor ODR period ({1000.0/self.sensor_odr:.3f} ms)"
            )
        self.ax_usb.set_title(
            "v6.3 capture timing — used to estimate effective Fs before uniform resampling"
        )
        self.ax_usb.set_xlabel("Sample interval index")
        self.ax_usb.set_ylabel("capture_us interval (ms)")
        self.ax_usb.grid(True, alpha=0.3)
        self.ax_usb.legend()

        self.diag_fig.tight_layout()
        self.diag_canvas.draw_idle()

    def render_metrics(self):
        a = self.analysis
        cq = a["capture_quality"]
        lines = []

        lines.append("TIME-BASE / CONFIGURATION\n")
        lines.append(f"Sensor accelerometer ODR readback: {self.sensor_acc_fs:.6f} Hz\n")
        lines.append(f"Sensor gyroscope ODR readback:     {self.sensor_gyr_fs:.6f} Hz\n")
        lines.append(f"Effective capture Fs (linear fit): {cq['effective_fs_hz']:.6f} Hz\n")
        lines.append(f"Effective capture Fs (median dt):  {cq['median_fs_hz']:.6f} Hz\n")
        lines.append(f"Analysis Fs:                       {a['fs']:.6f} Hz\n")
        lines.append(f"Nyquist:                           {a['nyquist_hz']:.6f} Hz\n")
        lines.append(f"Decimation factor:                 {a['decimation']['factor']}\n")
        lines.append(f"Anti-alias cutoff:                 {a['decimation']['anti_alias_cutoff_hz']}\n")

        rate_error = 100.0 * (cq["effective_fs_hz"] - a["sensor_odr_hz"]) / a["sensor_odr_hz"]
        lines.append(f"Capture-rate error vs sensor ODR:  {rate_error:+.3f} %\n")

        lines.append("\nCAPTURE-TIME QUALITY\n")
        for k in (
            "mean_dt_ms", "median_dt_ms", "std_dt_ms", "jitter_cv_percent",
            "min_dt_ms", "max_dt_ms", "large_gap_count", "fit_residual_rms_us"
        ):
            lines.append(f"{k}: {cq[k]}\n")

        lines.append("\nSAMPLE-INDEX QUALITY\n")
        for k, v in a["index_quality"].items():
            lines.append(f"{k}: {v}\n")

        if a["firmware_stats"]:
            lines.append("\nLATEST FIRMWARE #STAT\n")
            for k, v in a["firmware_stats"].items():
                lines.append(f"{k}: {v}\n")

        lines.append("\nACCELERATION METRICS\n")
        lines.append(pd.DataFrame(a["metrics"]).to_string(index=False))

        rows = []
        for tr, peaks in a["peaks"].items():
            for peak in peaks:
                rows.append({"trace": tr, **peak})
        lines.append("\n\nACCEPTED FFT PEAKS\n")
        lines.append(pd.DataFrame(rows).to_string(index=False) if rows else "No accepted peaks.")

        self.data_text.delete("1.0", "end")
        self.data_text.insert("1.0", "".join(lines))

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def stationary_validation(self):
        if self.analysis is None:
            messagebox.showerror("Validation", "Acquire and process a stationary dataset first.")
            return

        try:
            master, _, capture = self.build_uniform_master()
        except Exception as exc:
            messagebox.showerror("Validation", str(exc))
            return

        acc_mean = np.array([np.mean(master[k]) for k in ("ax", "ay", "az")])
        gyr_mean = np.array([np.mean(master[k]) for k in ("gx", "gy", "gz")])
        acc_std = np.array([np.std(master[k], ddof=1) for k in ("ax", "ay", "az")])

        level = "PASS"
        notes = []

        iq = self.analysis["index_quality"]
        cq = self.analysis["capture_quality"]

        if iq["missing_samples"] or iq["duplicates"] or iq["backward"]:
            level = "FAIL"
            notes.append("Sample-index continuity failed.")

        if abs(self.sensor_acc_fs - self.sensor_gyr_fs) > 0.5:
            level = "FAIL"
            notes.append("Accelerometer and gyro ODR readbacks disagree.")

        if np.max(np.abs(acc_mean)) > 0.05:
            level = "FAIL"
            notes.append("Residual acceleration bias exceeds 0.05 m/s².")

        if np.max(np.abs(gyr_mean)) > 0.20:
            level = "FAIL"
            notes.append("Residual gyroscope bias exceeds 0.20 °/s.")

        rate_error_pct = 100.0 * abs(cq["effective_fs_hz"] - self.sensor_odr) / self.sensor_odr
        if rate_error_pct > 10.0:
            level = "FAIL"
            notes.append(
                f"Effective capture rate differs from sensor ODR by {rate_error_pct:.2f}% (>10%)."
            )
        elif rate_error_pct > 5.0 and level == "PASS":
            level = "REVIEW"
            notes.append(
                f"Effective capture rate differs from sensor ODR by {rate_error_pct:.2f}%. "
                "FFT scaling uses the measured capture clock, not the ODR."
            )

        if cq["jitter_cv_percent"] > 5.0:
            if level == "PASS":
                level = "REVIEW"
            notes.append(
                f"Capture-interval jitter CV is {cq['jitter_cv_percent']:.2f}%."
            )

        if cq["large_gap_count"] > 0:
            if level == "PASS":
                level = "REVIEW"
            notes.append(
                f"{cq['large_gap_count']} capture intervals exceeded 1.5× the median interval."
            )

        try:
            fw_read = int(self.firmware_stats.get("READ_ERRORS", 0))
            fw_status = int(self.firmware_stats.get("STATUS_ERRORS", 0))
            if fw_read or fw_status:
                level = "FAIL"
                notes.append(
                    f"Firmware reports READ_ERRORS={fw_read}, STATUS_ERRORS={fw_status}."
                )
        except Exception:
            pass

        vector_peaks = self.analysis["peaks"]["Vector"]
        if vector_peaks and level == "PASS":
            level = "REVIEW"
            notes.append(
                "Narrowband peaks remain in the stationary signal. Investigate their "
                "physical/electrical origin before treating them as structural modes."
            )

        if not notes:
            notes.append("Bias, packet continuity, and capture-time checks passed.")

        msg = [
            f"Stationary Validation: {level}",
            "",
            f"Sensor ACC ODR:        {self.sensor_acc_fs:.4f} Hz",
            f"Sensor GYR ODR:        {self.sensor_gyr_fs:.4f} Hz",
            f"Effective capture Fs:  {cq['effective_fs_hz']:.4f} Hz",
            f"FFT Nyquist:           {self.analysis['nyquist_hz']:.4f} Hz",
            f"Rate difference:       {rate_error_pct:.2f} %",
            f"Jitter CV:             {cq['jitter_cv_percent']:.3f} %",
            f"Large capture gaps:    {cq['large_gap_count']}",
            "",
            f"Residual accel mean [m/s²]: {acc_mean}",
            f"Residual gyro mean [°/s]:   {gyr_mean}",
            f"Accel std [m/s²]:           {acc_std}",
            "",
            f"Index quality: {iq}",
            "",
        ]
        msg.extend("• " + n for n in notes)

        if vector_peaks:
            msg.append("")
            msg.append("Accepted vector peaks:")
            msg.extend(
                f'• {p["frequency_hz"]:.3f} Hz | {p["snr_db"]:.1f} dB SNR'
                for p in vector_peaks
            )

        text = "\n".join(msg)
        messagebox.showinfo("Stationary Validation", text)
        self.log(text.replace("\n", " | "))

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    def generate_report(self):
        if self.analysis is None or self.processed is None:
            messagebox.showerror("Report", "Process a dataset first.")
            return

        parent = filedialog.askdirectory(title="Choose report folder")
        if not parent:
            return

        out = Path(parent) / f"Vibration_Report_v6_3_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)

        uniform_master, _, capture = self.build_uniform_master()
        proc = self.processed
        a = self.analysis

        raw_df = pd.DataFrame({
            "sample_index": capture["sample_index"],
            "capture_time_s": capture["capture_quality"]["capture_time_s"],
            "capture_us": capture["capture_us"],
            "ax_cal_mps2": capture["ax"],
            "ay_cal_mps2": capture["ay"],
            "az_cal_mps2": capture["az"],
            "gx_cal_dps": capture["gx"],
            "gy_cal_dps": capture["gy"],
            "gz_cal_dps": capture["gz"],
        })
        raw_df.to_csv(out / "raw_captured_calibrated.csv", index=False)

        proc_df = pd.DataFrame({
            "sample_index": proc["sample_index"],
            "sensor_time_s": proc["t_sensor"],
            "capture_us_decimated": proc["capture_us"],
            "ax_mps2": proc["ax"],
            "ay_mps2": proc["ay"],
            "az_mps2": proc["az"],
            "gx_dps": proc["gx"],
            "gy_dps": proc["gy"],
            "gz_dps": proc["gz"],
        })
        proc_df.to_csv(out / "processed_analysis_data.csv", index=False)

        peak_rows = []
        for tr, peaks in a["peaks"].items():
            for p in peaks:
                peak_rows.append({"trace": tr, **p})
        peaks_df = pd.DataFrame(peak_rows)
        peaks_df.to_csv(out / "accepted_fft_peaks.csv", index=False)

        metrics_df = pd.DataFrame(a["metrics"])
        metrics_df.to_csv(out / "vibration_metrics.csv", index=False)

        with pd.ExcelWriter(out / "complete_results.xlsx", engine="openpyxl") as xw:
            raw_df.to_excel(xw, sheet_name="Raw_Master", index=False)
            proc_df.to_excel(xw, sheet_name="Processed", index=False)
            metrics_df.to_excel(xw, sheet_name="Metrics", index=False)
            peaks_df.to_excel(xw, sheet_name="FFT_Peaks", index=False)

        metadata = {
            "created": datetime.now().isoformat(),
            "time_base_rule": "effective capture clock from Arduino capture_us; uniform linear resampling before FFT",
            "capture_us_used_to_estimate_effective_fs": True,
            "sensor_odr_used_as_fft_fs": False,
            "sensor_acc_odr_hz": self.sensor_acc_fs,
            "sensor_gyr_odr_hz": self.sensor_gyr_fs,
            "effective_capture_fs_hz": a["fs_master"],
            "capture_quality": {k:v for k,v in a["capture_quality"].items() if k not in ("capture_time_s","fitted_time_s")},
            "analysis_fs_hz": a["fs"],
            "nyquist_hz": a["nyquist_hz"],
            "decimation": a["decimation"],
            "sample_index_quality": a["index_quality"],
            "firmware_stats": a["firmware_stats"],
            "filter": {
                "type": self.filter_kind.get(),
                "low_hz": self.low_cut.get(),
                "high_hz": self.high_cut.get(),
                "order": self.filter_order.get(),
                "residual_dc_removed": self.remove_dc.get(),
            },
            "peak_rules": {
                "min_frequency_hz": self.min_freq.get(),
                "prominence_percent_max": self.prominence.get(),
                "min_spacing_hz": self.peak_spacing.get(),
                "min_local_snr_db": self.min_snr.get(),
                "local_noise_band_hz": self.local_band.get(),
                "max_peaks_per_trace": self.max_peaks.get(),
                "manual_amplitude_floor_mps2": self.amp_floor.get(),
            },
            "calibration": {
                "acc_bias_g": self.acc_bias_g.tolist(),
                "gyro_bias_dps": self.gyr_bias_dps.tolist(),
                "acc_noise_g": self.acc_noise_g.tolist(),
                "gyro_noise_dps": self.gyr_noise_dps.tolist(),
            },
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self._save_report_figures(out, capture)

        self._make_pdf(out, metrics_df, peaks_df)

        self.log(f"Complete report created: {out}")
        messagebox.showinfo("Report complete", f"Report generated at:\n{out}")

    def _save_report_figures(self, out, master):
        p = self.processed
        a = self.analysis

        # 1 Time domain
        fig, axs = plt.subplots(2, 1, figsize=(12, 8))
        for k, lab in (("ax", "X"), ("ay", "Y"), ("az", "Z")):
            axs[0].plot(p["t_sensor"], p[k], label=lab, lw=0.8)
        axs[0].set_title("Processed acceleration — uniformly resampled measured-capture time base")
        axs[0].set_ylabel("Acceleration (m/s²)")
        axs[0].grid(True, alpha=0.3)
        axs[0].legend()

        for k, lab in (("gx", "X"), ("gy", "Y"), ("gz", "Z")):
            axs[1].plot(p["t_sensor"], p[k], label=lab, lw=0.8)
        axs[1].set_title("Calibrated gyroscope")
        axs[1].set_xlabel("Uniform analysis time (s)")
        axs[1].set_ylabel("Angular velocity (°/s)")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend()
        fig.tight_layout()
        fig.savefig(out / "01_time_domain.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 2 FFT + PSD
        fig, axs = plt.subplots(2, 1, figsize=(12, 8))
        for name in ("X", "Y", "Z"):
            axs[0].plot(a["f"], a["A"][name], label=name, lw=0.8)
        axs[0].plot(a["f"], a["A"]["Vector"], label="Vector Spectrum", lw=1.5)
        axs[0].axvline(self.min_freq.get(), ls="--", lw=1,
                       label=f"Peak analysis ≥ {self.min_freq.get():g} Hz")
        for pp in a["peaks"]["Vector"]:
            axs[0].plot(pp["frequency_hz"], pp["amplitude_mps2"], "x")
            axs[0].annotate(
                f'{pp["frequency_hz"]:.2f} Hz\n{pp["snr_db"]:.1f} dB',
                (pp["frequency_hz"], pp["amplitude_mps2"]),
                xytext=(5, -22), textcoords="offset points", fontsize=8
            )
        axs[0].set_xlim(0, a["nyquist_hz"])
        axs[0].set_ylabel("Amplitude (m/s²)")
        axs[0].set_title(
            f"One-sided spectrum — effective Fs={a['fs']:.4f} Hz, Nyquist={a['nyquist_hz']:.4f} Hz"
        )
        axs[0].grid(True, alpha=0.3)
        axs[0].legend(ncol=3)

        for name in ("X", "Y", "Z"):
            axs[1].semilogy(a["fw"], a["P"][name], label=name, lw=0.8)
        axs[1].semilogy(a["fw"], a["P"]["Vector"], label="Vector PSD (X+Y+Z)", lw=1.5)
        axs[1].set_xlim(0, a["nyquist_hz"])
        axs[1].set_xlabel("Frequency (Hz)")
        axs[1].set_ylabel("PSD [(m/s²)²/Hz]")
        axs[1].set_title("Welch power spectral density")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend(ncol=4)
        fig.tight_layout()
        fig.savefig(out / "02_fft_psd.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 3 Sample index + capture-time diagnostic
        fig, axs = plt.subplots(2, 1, figsize=(12, 8))
        idx = np.asarray(master["sample_index"])
        rel = idx - idx[0]
        ideal = np.arange(len(idx))
        axs[0].plot(ideal, rel - ideal, lw=0.8)
        axs[0].axhline(0, ls="--", lw=1)
        axs[0].set_title("Sample-index continuity error")
        axs[0].set_ylabel("Index error (samples)")
        axs[0].grid(True, alpha=0.3)

        cq = master["capture_quality"]
        t = np.asarray(cq["capture_time_s"])
        if len(t) > 2:
            dt_ms = np.diff(t) * 1000.0
            axs[1].plot(dt_ms, lw=0.7, label="Measured capture interval")
            axs[1].axhline(1000.0/cq["effective_fs_hz"], ls="--", lw=1,
                           label="Effective mean period")
            axs[1].axhline(1000.0/self.sensor_odr, ls=":", lw=1,
                           label="Sensor ODR period")
        axs[1].set_title("v6.3 capture timing used to estimate FFT sampling rate")
        axs[1].set_xlabel("Sample interval index")
        axs[1].set_ylabel("Δcapture (ms)")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend()
        fig.tight_layout()
        fig.savefig(out / "03_timebase_and_capture_diagnostics.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _make_pdf(self, out, metrics_df, peaks_df):
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, Image, PageBreak
            )
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib.units import cm

            doc = SimpleDocTemplate(
                str(out / "Vibration_Analysis_Report.pdf"),
                pagesize=A4,
                leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                topMargin=1.3 * cm, bottomMargin=1.3 * cm,
            )
            styles = getSampleStyleSheet()
            story = [
                Paragraph("Scientific Vibration Analysis Report", styles["Title"]),
                Paragraph(
                    "Arduino Nano 33 BLE Sense Rev2 / BMI270 — Scientific v5",
                    styles["Heading2"]
                ),
                Spacer(1, 8),
                Paragraph(
                    "FFT time base: effective v6.3 capture clock estimated from Arduino capture_us. "
                    "Calibrated signals are uniformly resampled before FFT/PSD; the BMI270 ODR is retained as a hardware diagnostic.",
                    styles["BodyText"]
                ),
                Spacer(1, 8),
                Paragraph(
                    f"ACC ODR: {self.sensor_acc_fs:.4f} Hz; "
                    f"GYR ODR: {self.sensor_gyr_fs:.4f} Hz; "
                    f"effective capture Fs: {self.analysis['fs_master']:.4f} Hz; "
                    f"analysis Fs: {self.analysis['fs']:.4f} Hz; "
                    f"Nyquist: {self.analysis['nyquist_hz']:.4f} Hz.",
                    styles["BodyText"]
                ),
                Spacer(1, 10),
            ]

            table_data = [["Axis", "RMS", "Peak", "Peak-to-peak"]]
            for _, r in metrics_df.iterrows():
                table_data.append([
                    r["axis"],
                    f'{r["rms_mps2"]:.6g}',
                    f'{r["peak_abs_mps2"]:.6g}',
                    f'{r["peak_to_peak_mps2"]:.6g}',
                ])
            story.append(Table(table_data, repeatRows=1))
            story.append(Spacer(1, 10))

            if len(peaks_df):
                story.append(Paragraph("Accepted FFT peaks", styles["Heading2"]))
                pdta = [["Trace", "Frequency (Hz)", "Amplitude", "SNR (dB)"]]
                for _, r in peaks_df.iterrows():
                    pdta.append([
                        r["trace"],
                        f'{r["frequency_hz"]:.3f}',
                        f'{r["amplitude_mps2"]:.5g}',
                        f'{r["snr_db"]:.1f}',
                    ])
                story.append(Table(pdta, repeatRows=1))

            story.append(PageBreak())
            for filename in (
                "01_time_domain.png",
                "02_fft_psd.png",
                "03_timebase_and_capture_diagnostics.png",
            ):
                story.append(Image(str(out / filename), width=18 * cm, height=10.5 * cm))
                story.append(Spacer(1, 8))

            doc.build(story)
        except Exception as exc:
            self.log(f"PDF generation warning: {exc}")


def main():
    root = tk.Tk()
    app = VibrationAnalyzer(root)

    def on_close():
        try:
            app.disconnect()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
