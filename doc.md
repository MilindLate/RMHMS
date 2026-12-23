# Aethelgard Rocket Telemetry HUD & Real-Time ML Health System
## Complete Technical Documentation, Real-World Deployment Guide & Reviewer Q&A

> **Purpose of this document:** A complete, presentation-ready guide explaining every module of the system, the technology choices, how the 3 machine learning models work, how to transition from simulation to real launch vehicles / static-fire test stands, and how to answer tough questions from scientists, aerospace engineers, and technical reviewers.

---

## Table of Contents
1. [Executive Overview](#1-executive-overview)
2. [Technology Stack & Design Rationale](#2-technology-stack--design-rationale)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
4. [Complete Module-by-Module Breakdown](#4-complete-module-by-module-breakdown)
5. [Telemetry Parameter Specification (78 Parameters)](#5-telemetry-parameter-specification-78-parameters)
6. [Deep Dive: The 3 Machine Learning Models](#6-deep-dive-the-3-machine-learning-models)
7. [Simulation, Fault Injection & Verification Suite](#7-simulation-fault-injection--verification-suite)
8. [Real-World Implementation Guide (Lab → Test Stand → Flight)](#8-real-world-implementation-guide-lab--test-stand--flight)
9. [Security, Safety Boundaries & Current Limitations](#9-security-safety-boundaries--current-limitations)
10. [Scientist & Aerospace Reviewer Q&A (20 Questions & Answers)](#10-scientist--aerospace-reviewer-qa-20-questions--answers)

---

## 1. Executive Overview

**Aethelgard Rocket Telemetry HUD** is a full-stack aerospace ground-control dashboard and real-time predictive vehicle health monitoring (IVHM — *Integrated Vehicle Health Management*) platform.

### The Problem It Solves
Traditional launch-control screens rely purely on **static red-line limits** (for example: *"alarm only after bearing temperature exceeds 120 °C"*). By the time a hard limit is breached during powered ascent, catastrophic failure can occur within milliseconds. In addition, operators must scan dozens of isolated plots simultaneously across propulsion, structure, avionics, and power.

### What This System Delivers
- **Real-time multivariate anomaly detection** that catches subtle, correlated sensor drift *before* individual hard limits trip.
- **Automated fault classification** across 7 operating states (Nominal + 6 physical failure modes), mapped directly onto an **interactive 3D CAD and 2D cutaway Digital Twin** of the vehicle.
- **Short-horizon predictive forecasting (+30 s)** estimating time-to-threshold (ETA) for critical thermal, structural, and electrical parameters.
- **Multi-vehicle, physics-aware adaptation** supporting **7 vehicle profiles** (4 orbital rockets + 3 guided missiles) across **4 propulsion modes** (`CRYOGENIC`, `SEMI_CRYOGENIC`, `LIQUID`, `SOLID`).
- **Dual-mode ML inference** — an instant **On-Device TypeScript ML engine** inside the browser (zero-latency fallback) and a real **Python FastAPI + scikit-learn server** (`ml_backend/`) executing trained models.

### System Snapshot (Verified Metrics)
| Metric | Value |
|---|---|
| Vehicle Profiles | 7 (4 Orbital Rockets, 3 Guided Missiles) |
| Propulsion Modes | 4 (`CRYOGENIC`, `SEMI_CRYOGENIC`, `LIQUID`, `SOLID`) |
| Mission Flight Phases | 6 (`PRE_LAUNCH` → `REENTRY_LANDING`) |
| Total Telemetry Parameters | **78** (catalogued in `rocket_telemetry_parameters.csv`) |
| Active ML Input Sensors | **13** + `is_solid_motor` context flag = **14 features** |
| Fault Classification Classes | **7** (Nominal + 6 fault signatures) |
| Trend Forecast Targets | **5** critical metrics (+30 s horizon & ETA) |
| Dedicated Operator Screens | **8** (`TV0` – `TV7`, hotkeys `1`–`7` + overview) |
| Digital Twin Sub-Assemblies | **13** addressable hardware parts |

---

## 2. Technology Stack & Design Rationale

### Frontend (Ground-Control HUD)
| Technology | Role | Why Chosen |
|---|---|---|
| **React 19 + TypeScript** | UI component architecture & strict typing | Prevents telemetry key mismatches between sensor specs, charts, and ML payloads via compile-time checks (`tsc --noEmit`). |
| **Vite 8** | Build tool & dev server | Fast cold starts, clean ES-module bundling, and lightweight static production output (`dist/`). |
| **Tailwind CSS v4** | Styling & layout system | Rapid, consistent drafting-grade visual language (metallic-gray / army-green / white rounded cards) with zero extra runtime CSS overhead. |
| **Three.js (`@types/three`)** | Interactive 3D CAD Digital Twin | Hardware-accelerated WebGL vehicle rendering allowing real-time per-part risk coloring, rotation, inspection, and cutaway viewing. |
| **Motion (`motion`)** | Smooth state transitions | Controlled, low-distraction micro-interactions for screen switching and live alerts. |
| **Lucide React** | Vector iconography | Clean, crisp aerospace/instrumentation symbols that scale sharply across displays. |
| **Typography** | `Space Grotesk`, `Inter`, `JetBrains Mono` | Display hierarchy (`Space Grotesk`), readable prose (`Inter`), and fixed-width tabular numbers (`JetBrains Mono`) so rapidly updating telemetry never jitters horizontally. |

### Backend & Machine Learning (`ml_backend/`)
| Technology | Role | Why Chosen |
|---|---|---|
| **Python 3.10+** | ML ecosystem standard | Industry standard for scientific computing, training, and rapid model iteration. |
| **FastAPI + Uvicorn** | REST inference API (`GET /health`, `POST /predict`, `POST /reset`) | Async high performance, automatic OpenAPI docs (`/docs`), low overhead, easy containerization. |
| **Pydantic** | Strict input/output validation | Rejects malformed sensor payloads, invalid propulsion modes, or missing required fields before reaching the models. |
| **scikit-learn** | Model training & inference | Proven, interpretable, fast, deterministic classical ML models (`IsolationForest`, `RandomForestClassifier`, `Ridge`, `StandardScaler`). |
| **NumPy & Pandas** | Numerical vectors & dataset I/O | Efficient array operations and CSV/feature pipeline handling. |
| **joblib** | Model serialization | Fast, compact storage and loading of trained scikit-learn pipelines (`.joblib`). |

### Testing & Simulation Tools (Zero External Dependencies)
- `ml_backend/replay_flight.py` and `ml_backend/test_ml_pipeline.py` use **only the Python standard library** (`urllib`, `csv`, `json`, `argparse`, `math`, `random`) so they run on any machine with Python installed to simulate flights, replay CSVs, and verify API contracts.

---

## 3. System Architecture & Data Flow

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        TELEMETRY DATA SOURCES                              │
│  [1] Built-In Physics Engine   [2] Fault Injector Bar   [3] CSV Replay     │
│  [4] Custom JSON Overrides     [5] Real Ground Station / Test-Stand Stream │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │  TelemetryFrame (78 parameters)
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                  FRONTEND TELEMETRY ENGINE (useTelemetryEngine.ts)         │
│  • Single-mission vehicle lock (Cryo / Semi-Cryo / Liquid / Solid)         │
│  • Phase state machine (PRE_LAUNCH -> IGNITION -> MAX_Q -> ... -> LANDING) │
│  • Alert log & black-box flight log snapshot recorder                      │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
┌──────────────────────────────────────┐   ┌─────────────────────────────────┐
│  PATH A: ON-DEVICE ML (Browser)      │   │  PATH B: PYTHON FASTAPI ML      │
│  (src/hooks/useMlHealthEngine.ts)    │   │  (ml_backend/ml_server.py)      │
│  • Multivariate residual anomaly %   │   │  • POST /predict (14 features)  │
│  • Softmax fault classifier          │   │  • IsolationForest (Anomaly %)  │
│  • Linear +30s trend & ETA           │   │  • RandomForest (7 classes)     │
│  • <1 ms latency, automatic fallback │   │  • Ridge lag window (+30s ETA)  │
└───────────────────┬──────────────────┘   └────────────────┬────────────────┘
                    └───────────────────┬───────────────────┘
                                        │  Unified MlPredictionSnapshot
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                  ACTIONABLE OPERATOR OUTPUTS (TV0 - TV7)                   │
│  • Per-part risk map (0.0..1.0) -> Colors 3D CAD & 2D Digital Twin parts   │
│  • Predictive Alert Log         -> Logs early warnings with confidence %   │
│  • Root-Cause Feature Ranking   -> Shows top sensor contributors           │
│  • Action Guidance              -> Concise engineering recommendation      │
│  • Rolling Session CSV Export   -> Feeds back into training & replay       │
└────────────────────────────────────────────────────────────────────────────┘
```

### Key Architectural Principle: Single Source of Truth
The exact same **14 feature names**, **baselines**, **fault class IDs**, **part IDs**, and **thresholds** are shared between:
- `rocket_telemetry_parameters.csv` (specification catalog)
- `src/hooks/useMlHealthEngine.ts` (browser engine & API client)
- `ml_backend/features.py` (Python training & inference server)
- `ml_backend/replay_flight.py` (simulation & CSV replay)

---

## 4. Complete Module-by-Module Breakdown

### A. Mission Selection & Workspace (`MissionSelectLobby.tsx`, `SaasRocketWorkspaceModal.tsx`, `rocketProfiles.ts`)
- Lets the operator choose one of **7 pre-configured vehicles** and **locks the entire HUD** to that vehicle's propulsion physics, nominal chamber pressure, dimensions, RF bands, and valid sensors:
  - **Orbital Rockets:** `Aethelgard-IX Cryo Heavy` (`CRYOGENIC`), `Valkyrie-M1 Kerolox Reusable` (`SEMI_CRYOGENIC`), `Vanguard-S4 All-Solid Orbital` (`SOLID`), `Hyperion-IV Storable Hypergolic` (`LIQUID`).
  - **Guided Missiles:** `Kestrel-II Solid Interceptor` (`SOLID`), `Horizon-L3 Ballistic Testbed` (`SOLID`), `Viper-HX Storable Liquid Missile` (`LIQUID`).
- **Telemetry Link & JSON Packet Console:** Lets operators inspect the telemetry link state and manually inject raw JSON key-value overrides directly into the live stream.

### B. Telemetry Engine (`src/hooks/useTelemetryEngine.ts`, `src/data/telemetrySpec.ts`)
- Generates realistic, time-synchronized sensor frames across **6 mission phases**: `PRE_LAUNCH`, `IGNITION`, `MAX_Q`, `STAGE_SEP`, `ORBITAL_INJECTION`, and `REENTRY_LANDING`.
- Tracks mission elapsed time (`MET`), dynamic pressure curve (Max-Q bell), thrust/throttle trim, gimbal bias, battery state-of-charge, alert logs, and black-box snapshots.
- Supports **override merging** (`customOverrides`) so fault injectors, JSON packets, and CSV replays override any parameter smoothly without stopping the HUD clock.
- Maintains **mode safety**: solid motors automatically disable turbopump fields and route `HARD_START` faults to `solid_grain`.

### C. All 8 Operator Screens (`src/components/screens/`)
| Screen ID | Component | Purpose & Key Features |
|---|---|---|
| `TV0_DIGITAL_TWIN` | `DigitalTwinScreen.tsx` + `CadModelViewport3D.tsx` | Interactive **3D CAD (Three.js)** and **2D cutaway schematic** of 13 vehicle assemblies. Clicking any part reveals engineering explanations and a **per-part fault simulator**. Parts automatically glow amber/red driven by live ML risk scores. |
| `TV1_PROPULSION` | `PropulsionScreen.tsx` | Chamber pressure ($P_c$), mixture ratio, injector ΔP, turbopump RPM/vibration/bearing temp (liquid/cryo), or head-end pressure, grain burn rate & field-joint temp (solid). Includes `FuelHeatmapModal`. |
| `TV2_STRUCTURAL` | `StructuralScreen.tsx` | Interstage axial strain (µε), acoustic SPL (dB), dynamic pressure, thermal stress, bending loads, and `AcousticVibrationHeatmapOverlay` with live Max-Q stress testing. |
| `TV3_AVIONICS_GNC` | `AvionicsScreen.tsx` | **Vehicle-adaptive GNC screen:** For **Orbital Rockets**, shows gravity-turn trajectory, fairing/bell wireframe, and payload separation vectors. For **Guided Missiles**, switches to range-scaled engagement corridor, finned/canard wireframe, CEP bullseye accuracy, and band-aware RF Smith chart. |
| `TV4_ELECTRICAL_SAFETY` | `ElectricalSafetyScreen.tsx` | Main 28 V DC bus, battery pack voltage/current/thermal margins, Flight Termination System (FTS) readiness, and `BatteryAndAlertOverlay`. |
| `TV5_MULTI_WALL` | `MultiWallMatrixScreen.tsx` (`MULTI_WALL`) | Mission-control overview combining condensed live health feeds across subsystems on one wall view. |
| `TV6_TELEMETRY_MATRIX` | `MultiWallMatrixScreen.tsx` (`PARAM_MATRIX`) | Full tabular live telemetry matrix displaying **every active parameter** for the selected vehicle mode with nominal ranges, critical limits, units, and click-to-inspect graphs (`GraphInspectModal`). |
| `TV7_ML_HEALTH` | `MLHealthScreen.tsx` | Dedicated ML operations screen: **Vehicle Health Score**, **Anomaly Probability strip chart**, **7-class Fault Classifier bars** (clickable to jump to the faulty part in 3D/2D), **+30 s Trend Forecast curve with uncertainty band & ETA**, **Root-Cause Sensor Ranking**, **On-Device / FastAPI switcher**, **7-scenario Fault Test Bar**, and **CSV Flight Replay / Export**. |

### D. Supporting Modals & Overlays
- `FlightLogModal.tsx` — Timestamped event and black-box snapshots with one-click **Replay Phase in HUD**.
- `LaunchChecklistSidebar.tsx` — Guided pre-launch readiness checks.
- `GraphInspectModal.tsx` — Focused expanded inspection view for any telemetry plot.
- `HudPanel.tsx` & `src/components/ui/` — Shared drafting-styled card containers and motion primitives.

### E. Dual-Mode ML Inference (`src/hooks/useMlHealthEngine.ts` + `ml_backend/`)
- In **`ON_DEVICE`** mode, the browser computes anomaly error, softmax fault probabilities, root-cause feature z-scores, and linear +30 s trend forecasts in **<1 ms** with zero network dependency.
- In **`FASTAPI`** mode, the HUD sends `POST http://localhost:8000/predict` with `{ rocket_id, propulsion_mode, phase_id, met_seconds, values }` and renders the real scikit-learn predictions, probabilities, per-part risks, and ETA forecasts returned by Python. If the server disconnects, the UI reports the error cleanly without freezing.

---

## 5. Telemetry Parameter Specification (78 Parameters)

The complete catalog is stored in `rocket_telemetry_parameters.csv` (and `public/rocket_telemetry_parameters.csv`).

### Breakdown by Subsystem
| Subsystem | Parameter Count | Examples |
|---|---|---|
| Propulsion | 19 | Chamber pressure, turbine RPM, radial vibration, gas void fraction, bearing temp, injector ΔP |
| Structural | 18 | Interstage strain, fairing acoustic SPL, skin temp, bending moment, vibration modes |
| Avionics & GNC | 12 | Pitch/yaw/roll rates, IMU drift, guidance corridor σ, TMR voting discrepancy, RF SNR |
| Electrical | 9 | Main 28 V bus voltage, battery current, SoC, pack temperature, FTS arm status |
| Solid Motor (SRB) | 7 | Head-end pressure, field-joint temperature, grain regression rate, case hoop stress |
| Operational Infrastructure | 6 | Pad umbilical status, tanking/purge pressures, ground link heartbeat |
| Environmental | 5 | Ambient temp/pressure, wind shear, dynamic pressure ($q$), Mach number |
| Fault Protection | 2 | Fault isolation bitmask, abort/watchdog indicators |
| **Total** | **78** | |

### Mode Compatibility
- **Cryogenic:** 71 active parameters
- **Semi-Cryogenic:** 71 active parameters
- **Liquid (Storable/Hypergolic):** 68 active parameters
- **Solid Motor (SRB / Solid Missile):** 57 active parameters

### The 14 Ordered Features Fed to ML Models (`ml_backend/features.py`)
1. `chamber_pressure_bar` (baseline 200 bar)
2. `radial_displacement_um` (baseline 12 µm — turbopump shaft wobble)
3. `pump_inlet_gas_void_fraction_pct` (baseline 0.8 %)
4. `bearing_temperature_c` (baseline 60 °C)
5. `srb_head_end_pressure_bar` (baseline 110 bar)
6. `srb_field_joint_temp_c` (baseline 48 °C)
7. `srb_grain_regression_rate_mms` (baseline 9.8 mm/s)
8. `chamber_wall_temperature_k` (baseline 3000 K)
9. `nozzle_acoustic_vibration_g_rms` (baseline 13.5 g RMS)
10. `structural_strain_microstrain` (baseline 410 µε)
11. `aerodynamic_acoustic_noise_db` (baseline 132 dB)
12. `main_bus_voltage_v` (baseline 28.0 V)
13. `sensor_voting_discrepancy_pct` (baseline 0.6 %)
14. `is_solid_motor` (`0.0` for Liquid/Cryo/Semi-Cryo, `1.0` for Solid)

---

## 6. Deep Dive: The 3 Machine Learning Models

All 3 models are trained by `ml_backend/train_models.py` (750 samples per class = **5,250 labeled frames** across liquid & solid modes, plus **800 synthetic time series per forecast metric**) and served by `ml_backend/ml_server.py`.

### Model 1 — Anomaly Detection (`IsolationForest`)
- **Artifact:** `ml_backend/models/anomaly_model.joblib`
- **Pipeline:** `StandardScaler` → `IsolationForest`
- **Training strategy:** **Semi-supervised (nominal only)** — learns the normal flight manifold *without* needing examples of every possible failure.
- **How it works:** Randomly partitions feature space using decision trees. Anomalous points sit in sparse regions and are isolated in **fewer splits** (shorter average path length).
- **Calibration:** Raw anomaly scores are converted via learned training percentiles into an operator-friendly **`0% – 100%` Anomaly Probability** and **Health Score** (early-warning threshold at **52%**).
- **Why chosen:** Detects *unknown-unknown* drift patterns that have never been labeled before, runs in milliseconds, and handles correlated multivariate inputs well.

### Model 2 — Fault Classification (`RandomForestClassifier`)
- **Artifact:** `ml_backend/models/fault_classifier.joblib`
- **Pipeline:** `StandardScaler` → balanced `RandomForestClassifier`
- **7 Fault Classes & Hardware Mapping:**

| Fault Class | Primary Hardware Part | Physical Signature |
|---|---|---|
| `NOMINAL` | `combustion_chamber` | All 13 sensors near baseline |
| `PUMP_CAVITATION` | `fuel_pump` *(liquid/cryo only)* | High shaft wobble, high gas void %, rising bearing temp, slight $P_c$ dip |
| `HARD_START` | `combustion_chamber` *(or `solid_grain` on solid)* | Sharp chamber/head-end pressure overshoot + high wall temperature |
| `NOZZLE_EROSION` | `nozzle_tvc` | Rising nozzle acoustic vibration, elevated wall temp, SRB joint heat/burn rate |
| `STRUCTURAL_BUCKLING` | `interstage_airframe` | High axial strain (µε) + high fairing acoustic noise (dB) |
| `POWER_BUS_SAG` | `electrical_fts` | Main 28 V rail dropping below nominal (~20–26 V) |
| `SENSOR_CORRIDOR_FAULT` | `avionics_gnc` | Rising triplex voter (TMR) channel discrepancy % |

- **Physics masking:** On `SOLID` vehicles, `PUMP_CAVITATION` probability is forced to zero and re-normalized, preventing physically impossible diagnoses.

### Model 3 — Trend & Threshold Forecaster (`Ridge` Lag Regression)
- **Artifact:** `ml_backend/models/trend_forecaster.joblib`
- **How it works:** Maintains a per-vehicle rolling window (`deque`) of the last **12 samples** for 5 critical metrics (`main_bus_voltage_v`, `structural_strain_microstrain`, `bearing_temperature_c`, `srb_field_joint_temp_c`, `chamber_wall_temperature_k`). Each metric has a trained `Ridge` regressor (L2-regularized linear model) predicting the **+30 s delta** and calculating **ETA to critical threshold**:
  - `main_bus_voltage_v` → limit `22.0 V` (`LOW`)
  - `structural_strain_microstrain` → limit `850.0 µε` (`HIGH`)
  - `bearing_temperature_c` → limit `120.0 °C` (`HIGH`)
  - `srb_field_joint_temp_c` → limit `85.0 °C` (`HIGH`)
  - `chamber_wall_temperature_k` → limit `3600.0 K` (`HIGH`)
- **Why chosen:** Unlike an LSTM, Ridge regression cannot hallucinate unstable exponential oscillations on short buffers, trains in seconds, exposes interpretable coefficients, and remains reliable under limited flight data.

---

## 7. Simulation, Fault Injection & Verification Suite

| Tool / File | Purpose | Command / Usage |
|---|---|---|
| **In-HUD Fault Bar** (`TV7_ML_HEALTH`) | One-click injection of all 7 fault classes (updates KPIs, charts, alerts & 3D/2D Twin instantly) | Click any button in **Test Fault:** bar |
| **In-HUD Sample Flight & Replay CSV** | Replays a 60 s flight CSV with a fault ramp at 2 Hz in the browser | Click **Sample Flight** or **Replay CSV** |
| **In-HUD Export CSV** | Saves rolling session telemetry (up to 300 rows) using exact ML schema | Click **Export CSV** |
| `ml_backend/replay_flight.py` | Zero-dependency simulator, CSV replay client & fault accuracy checker | `python ml_backend/replay_flight.py --csv ml_backend/sample_flight_liquid.csv --rate 5` |
| `ml_backend/test_ml_pipeline.py` | Offline contract test + live FastAPI end-to-end verification | `python ml_backend/test_ml_pipeline.py --live http://localhost:8000` |
| `sample_flight_liquid.csv` & `sample_flight_solid.csv` | Pre-generated 60 s sample flights (available in both `ml_backend/` and `public/`) | Ready for immediate testing |

---

## 8. Real-World Implementation Guide (Lab → Test Stand → Flight)

### Stage 1: University / Sounding Rocket Ground Station
```text
Flight Computer (STM32 / Teensy / ESP32)
  └─▶ RF Transceiver (LoRa 433/915 MHz or S-band)
        └─▶ Ground Station USB/Serial Python Bridge (pyserial)
              ├─▶ Logs raw CSV to disk (flight black box)
              ├─▶ Sends 1–10 Hz frames -> POST http://localhost:8000/predict
              └─▶ Streams WebSocket/REST -> Aethelgard HUD (operator laptop)
```
**Sensors needed to replace simulation:** Pressure transducer ($P_c$), K/C-type thermocouples (wall/joint temp), piezo accelerometer (vibration), strain gauge + HX711/ADS1256 amplifier, voltage divider/INA226 (bus voltage), redundant IMU (TMR voting).

### Stage 2: Static-Fire Engine Test Stand (Most Practical First Real Deployment)
1. **Acquire raw signals** via NI CompactDAQ / PLC / LabVIEW at high rate (100 Hz – 10 kHz for vibration & acoustics).
2. **Compute window features** (RMS vibration, rolling mean, FFT peaks, ΔP slope) every 100–500 ms so fast physics isn't lost when downsampling to the ML endpoint.
3. **Record 5–10 nominal hot-fire burns** and **export CSV** using the exact 13 ML columns in `rocket_telemetry_parameters.csv`.
4. **Retrain `train_models.py`** on your real hot-fire data (especially `IsolationForest` on nominal burns only).
5. **Run in shadow mode** (advisory display only — independent mechanical relief valves & red-line PLC keep abort authority).

### Stage 3: Production Launch Vehicle / Missile Ground Control Room
- **Protocol Ingestion:** Replace JSON polling with an **adapter service** decoding `IRIG-106`, `CCSDS`, `SpaceWire`, or `UDP multicast` telemetry frames into a **ring buffer / message broker** (e.g., NATS, ZeroMQ, or Kafka).
- **WebSocket Push:** Upgrade `/predict` from REST polling to bidirectional WebSockets (or gRPC internally) for deterministic sub-10 ms broadcast to multiple operator consoles.
- **Data Isolation:** Keep the HUD and ML server strictly on an **air-gapped, read-only telemetry tap** (data diode) separated from command uplink and Flight Termination Systems (FTS).
- **Auth & Security:** Put FastAPI behind TLS/HTTPS reverse proxy, lock down `ALLOWED_ORIGINS` (never `*` in production), add JWT/mTLS authentication, and version every trained model artifact with SHA-256 checksums.

### Stage 4: Onboard Edge Deployment (Optional Advanced Step)
- Export scikit-learn models to **ONNX** (`skl2onnx`) or **C code** (`m2cgen` / `treelite`) for deterministic, zero-Python inference on flight-grade ARM/FPGA/RISC-V hardware.
- Benchmark worst-case execution time (WCET), memory footprint, and thermal behavior under radiation/vibration qualification.

### Checklist for Replacing Synthetic Data with Real Data
1. Collect calibrated, time-synchronized logs (UTC / GPS PPS timestamped).
2. Handle sensor dropouts explicitly (last-value hold with staleness flag, never feed `NaN` or `0.0` silently).
3. Perform **leave-one-flight-out cross-validation** (never random row split on time-series data — that causes data leakage!).
4. Tune the anomaly gate (`52%` default) using **Precision-Recall / ROC** curves based on acceptable false-alarm rate vs missed-fault cost.
5. Tag every model with flight configuration ID (engine version, nozzle geometry, propellant temperature).

---

## 9. Security, Safety Boundaries & Current Limitations

Being transparent about what this system **is** and **is not** establishes engineering credibility:

1. **Advisory Only (Zero Closed-Loop Abort Authority):** This system *assists human engineers* and highlights emerging risks. Hardware red-line PLCs, pyrotechnic/FTS circuits, and pressure relief valves must remain completely independent.
2. **Synthetic Training Data:** The included `.joblib` models are trained on physics-inspired synthetic distributions in `train_models.py`, *not* on certified hot-fire flight datasets. Real deployment **requires retraining** on vehicle-specific logs.
3. **Single-Frame Snapshot Limits:** Current `IsolationForest` and `RandomForest` evaluate per-frame values plus a 12-sample lag window for `Ridge`. High-frequency phenomena (e.g., 2–5 kHz cavitation harmonics or combustion instability) require **upstream FFT/band-energy feature extraction** before hitting the API.
4. **No Certification:** Not qualified under **DO-178C** (airborne software) or **ECSS** flight-safety standards. Appropriate as a ground-control decision-support, research, or test-stand prototype.
5. **Network Security:** Local dev uses `http://localhost:8000` with permissive CORS for ease of testing. Production requires HTTPS, strict origin allowlists, authentication, and network segmentation.

---

## 10. Scientist & Aerospace Reviewer Q&A (20 Questions & Answers)

### Machine Learning & Statistics

**Q1. Why did you choose Isolation Forest instead of a Deep Autoencoder for anomaly detection?**
> **A:** With limited real aerospace fault data, Isolation Forest gives strong baseline performance without requiring thousands of labeled anomalies or GPU tuning. It is fast, deterministic, easy to interpret, and requires far fewer hyperparameters than an autoencoder. Once hundreds of real hot-fire burns are collected, an LSTM/TCN autoencoder can be benchmarked directly against it using the same REST contract.

**Q2. Your training data is synthetic. Doesn't that mean the model won't generalize to a real rocket?**
> **A:** Yes — synthetic data validates the *software pipeline, feature contract, real-time latency, UI alerting, and failure-mode routing*, not real-world accuracy. Before any live test, `train_models.py` must be retrained on real static-fire burns and calibrated flight logs (plus domain-randomized physics simulator data such as RocketPy/OpenRocket).

**Q3. Why use a random `train_test_split` in the starter script when flight telemetry is a time series?**
> **A:** Great catch. In the synthetic generator, rows are i.i.d. per class, so a stratified random split works for smoke-testing. On **real sequential flight logs**, consecutive samples are strongly autocorrelated — so we must switch to **grouped / leave-one-flight-out cross-validation** to prevent temporal data leakage and get honest generalization metrics.

**Q4. How do you distinguish a real hardware failure from a single bad sensor?**
> **A:** By using **two complementary checks**: (1) **cross-sensor physical correlation** (real pump cavitation simultaneously raises shaft wobble, gas void fraction, and bearing heat while slightly lowering $P_c$; a broken vibration probe only spikes that single channel), and (2) **TMR (Triple Modular Redundancy) voting discrepancy** (`sensor_voting_discrepancy_pct`), which explicitly flags sensor disagreement under `SENSOR_CORRIDOR_FAULT`.

**Q5. Why use Ridge regression instead of an LSTM/GRU for the +30 s forecast?**
> **A:** An LSTM trained on small or noisy data can extrapolate wildly or oscillate outside physical bounds, which erodes operator trust. Ridge regression is L2-regularized, smooth, fast, interpretable, and mathematically guaranteed not to overfit on a 12-sample rolling buffer. An LSTM or Temporal Fusion Transformer is better justified once long multi-burn historical datasets exist.

**Q6. What is the cost of a False Positive vs a False Negative during launch?**
> **A:** During terminal countdown, a **false positive** can trigger an unnecessary scrub (expensive delay), whereas in flight a **false negative** can cause loss of vehicle. Therefore, we separate **early ML warning (amber, ~52% anomaly gate)** for operator situational awareness from **independent hardware red-line abort limits**, and we calibrate decision thresholds using Precision-Recall curves per mission phase.

**Q7. Why did you calibrate Isolation Forest scores into 0–100% probabilities?**
> **A:** Raw `decision_function` values (e.g., `-0.14` to `+0.21`) are unintuitive for flight controllers under high stress. Mapping them against the nominal training percentile distribution produces a consistent, human-readable risk scale that maps cleanly to amber/red Digital Twin shading and threshold gates. *(Strictly speaking, it is a calibrated anomaly index rather than a Bayesian posterior probability.)*

**Q8. How does the system handle an "unknown-unknown" fault it was never trained to classify?**
> **A:** Even if the Random Forest classifier gives ambiguous/low-confidence labels across the 6 known faults, **Model 1 (Isolation Forest)** still flags the high anomaly score independently because it was trained strictly on *nominal* behavior. The Root-Cause Feature Ranking then points the engineer directly to whichever sensors diverged most from baseline.

---

### Propulsion & Aerospace Physics

**Q9. How does the model handle solid motors versus liquid/cryogenic engines without false alarms?**
> **A:** Both the frontend and `ml_backend/features.py` pass an explicit `is_solid_motor` flag and apply **physics masking**: solid motors skip turbopump sensors, mask `PUMP_CAVITATION` probability to zero, monitor SRB-specific parameters (`srb_head_end_pressure_bar`, `srb_field_joint_temp_c`, `srb_grain_regression_rate_mms`), and map `HARD_START` to `solid_grain` instead of the liquid combustion chamber.

**Q10. Turbopump vibration occurs at kilohertz frequencies. How can a 1–5 Hz REST API detect cavitation?**
> **A:** The API should **never** receive raw 5 kHz waveforms directly. In real deployment, an edge DSP/DAQ extracts compact **summary features per 100–500 ms window** (e.g., radial displacement RMS, bearing temperature slope, sub-synchronous FFT band power at 0.2×–0.8× shaft speed, inlet gas void fraction). Those summary metrics preserve high-frequency cavitation energy at low telemetry bandwidth.

**Q11. Why does nominal chamber pressure differ across engines? How do you avoid retraining for every rocket?**
> **A:** Sensor values should be normalized relative to the vehicle profile's nominal baseline (or mission phase curve) — `z = (x - baseline(phase, vehicle)) / scale`. Our browser engine already uses vehicle-specific baselines (`nominalChamberPressureBar`), and in multi-fleet production, scaling inputs by vehicle nominal curves enables better cross-vehicle transfer learning.

**Q12. During `PRE_LAUNCH`, chamber pressure is ~1 bar, not 200 bar. Why doesn't the system panic on the pad?**
> **A:** The feature extractor and ML engine are **phase-aware**. In `PRE_LAUNCH`, expected baselines for ignition-only metrics (`chamber_pressure_bar`, `srb_head_end_pressure_bar`, wall temperature, acoustic SPL) shift to standby/ambient values so parked vehicles stay green (~95–99% health).

**Q13. How does the Avionics screen stay technically accurate for both orbital rockets and guided missiles?**
> **A:** It dynamically switches geometry, coordinate scaling, and mission metrics based on `vehicleClass` (`ROCKET` vs `MISSILE`): rockets show gravity-turn ascent profiles, fairing/bell wireframes, and payload separation vectors; missiles switch to range-scaled engagement corridors, finned/canard interceptor wireframes, CEP bullseye accuracy, and band-aware RF link views.

---

### Real-Time Systems, Reliability & Safety

**Q14. What happens if the Python FastAPI server crashes or lags during a critical flight phase?**
> **A:** The HUD is **fault-tolerant by design**: it surfaces the connection error clearly without freezing the rendering loop and retains the built-in **On-Device ML engine** (`<1 ms` latency) so operators can switch back immediately in one click. Flight-critical hardware remains completely decoupled from the web UI.

**Q15. Is Python FastAPI fast enough for real-time launch telemetry?**
> **A:** Yes for **advisory ground monitoring at 1–20 Hz** — scikit-learn inference for a single 14-feature vector typically completes in **~1–5 ms** on a standard CPU (plus local loopback HTTP overhead). For kilohertz closed-loop flight control, Python would **not** be used; that requires compiled C/C++/Rust or FPGA hardware running on an RTOS.

**Q16. Could an ML false alarm accidentally trigger the Flight Termination System (FTS)?**
> **A:** **No.** The architecture enforces strict separation: this platform is strictly **read-only advisory telemetry visualization and anomaly alerting**. FTS arm/terminate authority stays on physically isolated, redundant, human-authorized or certified autonomous flight safety hardware.

**Q17. How do you handle dropped, noisy, or delayed RF packets mid-flight?**
> **A:** `safe_float()` in `features.py` sanitizes `NaN`, `Inf`, and missing keys to phase-appropriate defaults so the pipeline never crashes. In production, each telemetry packet must also carry a **sequence ID and GPS/UTC timestamp** so stale or dropped frames are flagged visibly in the UI (preventing the forecaster from treating frozen values as "zero slope / safe").

**Q18. How does this connect to DO-178C or aerospace software certification?**
> **A:** Ground-based operator decision-support tools typically fall under much lower Design Assurance Levels (or non-safety advisory class) than airborne flight-control code. Moving ML *onboard* for autonomous abort would require formal verification, deterministic execution bounds, complete traceability of training data, and static analysis — generally using compiled, frozen models without dynamic Python runtimes.

---

### Validation & Scalability

**Q19. How would you validate this system before trusting it on a real launch?**
> **A:** Follow a **4-stage V&V ladder**: (1) **Software-in-the-Loop (SIL)** — automated regression tests (`test_ml_pipeline.py`) & physics-simulator CSV replays; (2) **Hardware-in-the-Loop (HIL)** — inject real sensor voltages/noise into the flight computer and verify telemetry framing; (3) **Static-Fire Shadow Mode** — monitor real hot-fire burns without abort authority and measure false-alarm rate; (4) **Post-flight retraining & threshold lock** before active launch-control use.

**Q20. Can this monitor multiple rockets or a fleet of reusable boosters simultaneously?**
> **A:** Yes, with minor scaling: `ml_server.py` already keys rolling forecast buffers by `rocket_id`, so multiple vehicles do not contaminate each other's time-series windows. For a large fleet, you would deploy stateless FastAPI worker replicas behind a load balancer, move rolling buffers into Redis, store time-series telemetry in TimescaleDB/InfluxDB, and log all predictions for drift auditing.

---

## Quick Reference: Local Setup Commands

```bash
# Terminal 1 — Frontend HUD (http://localhost:3000)
npm install
npm run dev

# Terminal 2 — Train Models & Start FastAPI (http://localhost:8000)
pip install -r ml_backend/requirements.txt
python ml_backend/train_models.py
uvicorn ml_backend.ml_server:app --host 0.0.0.0 --port 8000 --reload

# Terminal 3 — Automated Verification & Flight Replay
python ml_backend/test_ml_pipeline.py --live http://localhost:8000
python ml_backend/replay_flight.py --csv ml_backend/sample_flight_liquid.csv --rate 5
```

---

*Document generated directly from the Aethelgard Rocket Telemetry HUD repository source, `rocket_telemetry_parameters.csv`, `ml_backend/`, and verified build state.*
