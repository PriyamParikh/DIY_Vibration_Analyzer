# DIY_Vibration_Analyzer

Measure vibration on a 3D printer using the **Arduino Nano 33 BLE Sense Rev2** and its onboard **BMI270** motion sensor. The Python desktop app displays live acceleration and angular velocity over USB. After each recording, it calculates vibration levels and shows which frequencies contribute most to the motion.

For a first experiment, record the printer at rest and then during a print. Keep the mounting position, orientation and analysis settings the same. Compare the X, Y and Z axes to see where vibration increases and which peaks appear during printing.

## What you can measure

- **Live motion** — three-axis acceleration in m/s² and angular velocity in degrees per second.
- **Vibration levels** — root mean square (RMS) acceleration, peak amplitude, peak-to-peak amplitude, crest factor, skewness and excess kurtosis.
- **Frequency content** — a one-sided fast Fourier transform (FFT) with a Hann window and a Welch power spectral density (PSD) estimate. Adjust peak prominence, spacing and local signal-to-noise thresholds.
- **Recording quality** — sample continuity, effective capture rate, timing jitter and gaps between readings.

## Set up the hardware

You need an Arduino Nano 33 BLE Sense Rev2, a USB data cable, a secure mount and a computer with the Arduino IDE and Python 3. The onboard sensor requires no external wiring. The firmware uses USB serial at 460800 baud.

1. In the Arduino IDE, install board support for the Nano 33 BLE Sense Rev2 and the `Arduino_BMI270_BMM150` library.
2. Open `Nano33BLE_Rev2_Vibration_Streamer_v6_3_DRDY_MAPPED.ino` in its matching sketch folder.
3. Select the board and USB port, upload the sketch and close the Serial Monitor so the Python app can use the port.
4. With the printer stopped, secure the board at the measurement point. Record the axis orientation and keep the cable clear of the printer’s travel path.

## Run the desktop app

Open a terminal in the folder containing `vibration_analyzer_gui_v6_3_1.py`. Use the same Python installation for both commands.

**Windows with Python 3.13**

```powershell
py -3.13 -m pip install numpy scipy pandas matplotlib pyserial openpyxl reportlab
py -3.13 vibration_analyzer_gui_v6_3_1.py
```

**Linux or macOS**

```bash
python3 -m pip install numpy scipy pandas matplotlib pyserial openpyxl reportlab
python3 vibration_analyzer_gui_v6_3_1.py
```

The app uses Tkinter. Run `python3 -m tkinter` or `py -3.13 -m tkinter` to check that a test window opens. On Debian-based systems, the Tkinter package is `python3-tk`.

## Make your first recording

1. **Connect.** Click **Refresh**, select the serial port and click **Connect / Disconnect**. Wait for the sensor output data rate (ODR) to appear.
2. **Calibrate.** Keep the mounted board still and select **Calibrate While Stationary**. The default is 2,000 samples. Save the offsets as JSON. Recalibrate after changing orientation because the stationary mean includes gravity.
3. **Check the baseline.** Select **Stationary baseline diagnostic**, click **Apply Recommended Profile**, then **Start Acquisition**. Let the default 8,000 samples complete. Select **Stationary Validation** and save the baseline report.
4. **Compare operating conditions.** Apply **Publication / general vibration** for a 1–70 Hz band-pass filter. Record a fresh idle run and a printing run under that same profile. Save each report before starting the next recording.
5. **Review the results.** Check **Time-Base / Capture Diagnostics** first. Then compare **Metrics / Peaks** and **FFT / PSD**. After changing filter settings, click **Reprocess Current Data**.

## Why the sampling rate matters

In one stationary test, the BMI270 reported **199.68 Hz** while the captured samples arrived at **177.85 Hz**. The corresponding Nyquist frequency was **88.93 Hz**. These values vary between recordings.

The v6.3.1 app estimates the effective rate from the Arduino’s `capture_us` timestamps and interpolates the readings onto a uniform time grid. The nominal 200, 100, 50 and 25 modes use the measured rate divided by 1, 2, 4 and 8, respectively.

**Check for long gaps even when sample numbers are consecutive.** The app blocks FFT processing for missing, repeated or reversed indices, but it can interpolate across a pause in the timestamps. Repeat an interrupted recording or analyse continuous segments separately. A spectral peak alone does not identify a mechanical fault.

## Export results

Click **Generate Complete Report** and choose a destination. Each recording gets a timestamped folder.

| File | Contents |
| --- | --- |
| `raw_captured_calibrated.csv` | Calibrated sensor readings with original timestamps and sample indices |
| `processed_analysis_data.csv` | Uniformly resampled signals after the selected processing steps |
| `accepted_fft_peaks.csv` and `vibration_metrics.csv` | Accepted frequencies, amplitudes and vibration statistics |
| `metadata.json` | Sampling rates, timing checks, calibration, filters and peak settings |
| `complete_results.xlsx` | Results workbook |
| `Vibration_Analysis_Report.pdf` and three PNG plots | Summary, time traces, spectra and timing diagnostics |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Port missing or busy | Close the Arduino Serial Monitor, check the USB data cable and click **Refresh**. |
| Sensor rate unconfirmed | Check that the v6.3 sketch is running and look for `#CFG` in **Log**. |
| FFT blocked by a sample-index error | Reconnect the board and repeat the recording. Preserve the original sample indices. |
| High cutoff too close to Nyquist | Reduce the upper cutoff or select a higher analysis rate. Check the actual rate shown after processing. |
| No PDF in the report folder | Check **Log** for a PDF warning and confirm that `reportlab` is installed in the Python interpreter running the app. |
