# Bearing condition analysis

A Flask dashboard for manually entered CWRU statistical feature records. The supplied CSV is preserved unchanged. No hardware integration or live telemetry is implemented.

## Run

Python 3.10+:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. Debug mode is disabled. Flask's built-in server is for local use; use a production WSGI server for deployment, pointing to `app:app`.

Run checks from this directory with `python -m unittest -v`. Dependencies must be installed first.

## Data and model

`test.csv` resolves relative to `app.py`, independent of the launch directory. It contains 2,300 records and ten exact class labels, each with 230 records. Feature order is defined once in `FEATURES`: max, min, mean, sd, rms, skewness, kurtosis, crest, form. Input UI, validation, and model frames follow that order. Display titles follow the supplied original interface. Units, extraction formulas, and acquisition conventions were not supplied and are not inferred.

The baseline is preserved: stratified 80/20 split with random_state=42; RandomForestClassifier with n_estimators=150, max_depth=10, random_state=42; fitting only the training partition. The held-out partition is not used for fitting. No accuracy or calibration claims are made.

## Labels and probabilities

No authoritative label mapping or dataset metadata accompanied the supplied files. All labels, including Normal_1, remain exact encoded dataset labels. No fault type, severity, location, or load is inferred from spelling. `VERIFIED_LABELS` in app.py is the single mapping location; future entries require a readable name and a project-provided authoritative source.

All model.classes_ entries are paired directly with predict_proba, then sorted descending. The predicted label's associated probability is explicitly looked up. Percentages are shown to four decimal places, including zero estimates, so their total stays approximately 100%. Random Forest estimates may be uncalibrated and do not guarantee real-world fault likelihood. There are no confidence thresholds. The app does not predict failure, remaining useful life, or faults outside its training classes.

## Validation and operational behavior

Each feature must be finite and within that column's inclusive observed minimum and maximum in the supplied CSV. These are conservative dataset-coverage limits, not physical validity or safety limits. They prevent extrapolation beyond observed marginal coverage; passing them does not establish that a combination is in-distribution. Limits use full stored precision; UI hints are rounded for readability. The same CSV determines bounds and the original model split; bounds are a coverage policy, not an evaluation metric.

`validate_features` and `predict_features` provide a reusable path for future feature sources. Empty, missing, malformed, nonfinite, and out-of-range inputs return field errors before prediction. Text inputs intentionally retain malformed submissions; server-side validation is authoritative. HTML is autoescaped.

Missing files/columns, empty data, blank/missing/padded labels, nonnumeric/nonfinite features, unsplittable classes, and training failures disable analysis with an HTTP 503 message. Invalid submitted features return HTTP 400. Server logs retain exception details; user pages do not show stack traces. Correct data and restart to retrain. Model prediction failures also return a generic 503. The model trains once per application process at startup, matching the baseline lifecycle.

## USB live monitor

The hardware section receives the CSV stream from the existing ESP32 sketch over USB serial. The firmware should run at 115200 baud and emit the exact header `timestamp_ms,motor_state,mpu_ok,ina_ok,ax_g,ay_g,az_g,voltage_v,current_ma,power_mw,rpm`. The current `Hardware_code.ino` already does this; no firmware or pin wiring change is needed.

Install the added `pyserial` dependency with `pip install -r requirements.txt`. Close Arduino Serial Monitor so it releases the COM port, then set `SERIAL_PORT` to the ESP32 port before starting Flask. In PowerShell, for example:

```powershell
$env:SERIAL_PORT = 'COM5'
$env:SERIAL_BAUD = '115200'
python app.py
```

Find the port in Arduino IDE under **Tools → Port**. Open http://127.0.0.1:5000; if the receiver opens after the ESP32 has already sent its one-time header, press its reset button once so the header is sent again. The page polls the local `/api/live` endpoint once per second. If `SERIAL_PORT` is unset, the monitor remains available and reports that serial input is disabled. The receiver reconnects after disconnects.

Rows are accepted only after the exact header, with 11 columns, finite numbers, recognized motor states, valid sensor flags, and bounded sensor values. Lines are limited to 512 bytes, the in-memory graph buffer to 300 samples, and malformed rows are counted and ignored. The dashboard displays received measurements only; it does not claim AI fault diagnosis or validated health classification. The existing CWRU manual classifier remains separate and unchanged.

Run the app checks with `python -m unittest -v` from this directory.

### Recording and CSV export

Use **Start recording** and **Stop recording** in the live panel to capture validated ESP32 rows. The session is held in memory, capped at 50,000 rows (about 16 minutes at 50 Hz), and is lost if Flask exits. Stop the session and download its CSV before closing Flask. The CSV uses the ESP32's original 11-column header. Downloaded data stays in memory until **Clear saved session** is selected; a new session cannot overwrite it accidentally. Recording must be cleared after download before another session can start.
