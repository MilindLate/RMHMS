# Aethelgard Rocket Telemetry HUD

An interactive, multi-display **Mission Control Telemetry HUD & Digital Twin** for monitoring **orbital launch vehicles (rockets)** and **guided missiles** across **Cryogenic, Semi-Cryogenic, Liquid Storable, and Solid Motor** propulsion systems — complete with a procedural **Three.js 3D CAD viewer**, **2D technical blueprints**, **vehicle-accurate avionics**, and a **real-time ML Health Detection engine** (on-device + optional Python FastAPI backend).

---

## Table of Contents

1. [Project Purpose](#project-purpose)
2. [Complete End-to-End Flow](#complete-end-to-end-flow)
3. [System Architecture](#system-architecture)
4. [Data Flow Architecture](#data-flow-architecture)
5. [Console Screens & Keyboard Shortcuts](#console-screens--keyboard-shortcuts)
6. [Vehicle-Accurate Avionics (Rocket vs. Missile)](#vehicle-accurate-avionics-rocket-vs-missile)
7. [3D CAD & 2D Digital Twin](#3d-cad--2d-digital-twin)
8. [Real-Time ML Health Detection Models](#real-time-ml-health-detection-models)
9. [Attaching a Python ML Backend (FastAPI / Flask)](#attaching-a-python-ml-backend-fastapi--flask)
10. [Default Fleet & Propulsion Modes](#default-fleet--propulsion-modes)
11. [Tech Stack & Design System](#tech-stack--design-system)
12. [Project Structure](#project-structure)
13. [Getting Started](#getting-started)

---

## Project Purpose

Aethelgard simulates how a modern aerospace mission control console monitors dozens of coupled vehicle subsystems in real time — **propulsion, structural mechanics, avionics & GNC, electrical power, range safety, and predictive vehicle health**. It is designed to be:

- **Safe for learning & demos**: Test hazardous faults (turbopump cavitation, hard starts, Max-Q strain, corridor/TMR faults) without real hardware risk.
- **Single-mission locked**: Once a mission is opened, every screen, sensor key, limit, trajectory scale, and 3D model locks strictly to that vehicle's physics — preventing cross-vehicle confusion.
- **ML-ready out of the box**: Runs three real-time health models locally in the browser and exposes a clean REST contract to plug in your own PyTorch, scikit-learn, or XGBoost server.

---

## Complete End-to-End Flow

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. MISSION SELECT LOBBY                                                 │
│    • Filter by Vehicle Class (All / Rockets / Missiles)                 │
│    • Filter by Propulsion (Cryogenic / Semi-Cryo / Liquid / Solid)      │
│    • Create, edit, or delete custom vehicle profiles                    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Open Mission / Quick Start
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. SINGLE-MISSION CONSOLE (Locked to Selected Vehicle)                  │
│    • Step 1: Connect Telemetry Link (handshake animation + rate lock)   │
│    • Step 2: Start Mission (moves from Pad Standby → Ignition → Flight) │
│    • Navigate 8 views via top tabs or keys [0]–[7]                      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Live Telemetry Frames
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. FLIGHT CONTROL & SIMULATION                                          │
│    • Switch flight phases: Pre-Launch → Ignition → Max-Q → Stage Sep    │
│      → Orbital Injection → Re-entry / Landing                           │
│    • Adjust playback speed (0.1x micro-slow to 2.0x fast) or Pause      │
│    • Inject global test scenarios or single-part faults                 │
│    • Trim throttle (65%–109%) and TVC gimbal bias (-25mm to +25mm)      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Live Frame + ML Inference
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. MONITORING, EARLY WARNINGS & LOGGING                                 │
│    • 3D/2D Digital Twin highlights faults & ML risk in amber/red        │
│    • ML Health predicts fault class, root-cause sensors & +30s ETA      │
│    • Predictive alerts auto-log into the Alert Log (cooldown-gated)     │
│    • Tools menu: Checklist, Fuel/Grain Heatmap, Flight Log (FDR),       │
│      Battery & Alerts, Vehicle Settings, Auto-Cycle, Export JSON        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## System Architecture

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (React 19 + Tailwind v4 + Motion)"]
        Lobby["MissionSelectLobby"]
        App["App.tsx (2-Bar Shell + Tools Menu)"]
        Screens["8 Console Views (TV0–TV7)"]
        Modals["Modals & Drawers\n(Checklist, Heatmap, Flight Log,\nBattery/Alerts, Graph Inspect, Studio)"]
        CAD["CadModelViewport3D\n(Three.js WebGL)"]
    end

    subgraph Engines["Simulation & Intelligence Layer (Custom Hooks)"]
        TE["useTelemetryEngine.ts\nPhysics Tick, Phase Sequencer,\nFault Injection, Alert & FDR Logs"]
        MLE["useMlHealthEngine.ts\nAnomaly Detector, Fault Classifier,\n+30s Trend Forecaster, Risk Merger"]
    end

    subgraph Data["Domain Data & 3D Builders"]
        RP["rocketProfiles.ts\n4 Rockets + 3 Missiles + Physics Bounds"]
        TS["telemetrySpec.ts\nParameters, Parts, Graphs, Phases"]
        CB["cad/buildVehicleCadModel.ts\n& aerospaceMaterials.ts"]
    end

    subgraph Ext["Optional External Backend"]
        FA["Python FastAPI / Flask Server\nPOST /predict (scikit-learn / PyTorch / XGBoost)"]
    end

    RP --> TE
    TS --> TE
    Lobby --> App
    App --> TE
    TE -->|"TelemetryFrame"| MLE
    MLE <-->|"Optional REST JSON"| FA
    MLE -->|"mlSnapshot + enhancedFrame"| App
    TE -->|"frame, alertLog, flightLog"| App
    App --> Screens
    App --> Modals
    Screens --> CAD
    CB --> CAD
```

---

## Data Flow Architecture

Every animation tick follows a strict unidirectional data flow:

1. **Profile & Spec Resolution**
   - `rocketProfiles.ts` supplies vehicle geometry, propulsion type, rated thrust, chamber pressure, propellant temperatures, structural strain limit, RF frequency, guidance mode, and payload/pod details.
   - `telemetrySpec.ts` defines the valid sensor parameters (`supportedSystems`), Digital Twin parts (`supportedModes`), and chart metadata (`GRAPH_SPECS`).
2. **Telemetry Frame Generation (`useTelemetryEngine.ts`)**
   - Computes live values for every sensor parameter based on the current **flight phase**, **mission elapsed time (MET)**, **throttle/gimbal trims**, **injected fault scenario** (or single-part fault), and any **custom packet overrides**.
   - Computes derived physics (TWR, gross liftoff mass, attitude Euler angles & quaternions, corridor deviation `σ`, Smith chart impedance locus, TMR voting channel deltas, and rolling plot history).
   - Evaluates hard fixed-threshold statuses (`NOMINAL`, `WARNING`, `CRITICAL`) per parameter and per Digital Twin part.
3. **Real-Time ML Inference (`useMlHealthEngine.ts`)**
   - Consumes the live `TelemetryFrame` on a calm ~650 ms cadence.
   - Runs either the **On-Device ML Engine** or calls the user's **FastAPI `/predict` endpoint** (with automatic fallback to On-Device if unreachable).
   - Outputs `MlPredictionSnapshot`: `healthScore`, `anomalyProbability`, `anomalyError`, `anomalyHistory`, `predictedFault`, `faultProbabilities`, `topFeatures`, `forecasts` (+30 s), and `partRiskScores` (`0..1`).
4. **Risk Layering & Predictive Alerts**
   - Merges ML part risk scores onto the vehicle part statuses to produce `enhancedFrame`:
     - ML risk `≥ 0.72` → highlights part **red (`CRITICAL`)**
     - ML risk `≥ 0.45` → highlights part **amber (`WARNING`)** even before hard limits trip
   - When `anomalyProbability ≥ 52%`, rate-limited early warnings (12-second cooldown per fault class) are pushed into the **Alert Log** with confidence %, top contributing sensor, and time-to-limit ETA.
5. **View Rendering & Inspection**
   - `App.tsx` passes `frame` to subsystem charts and `enhancedFrame` to `DigitalTwinScreen` (so both the **3D CAD** and **2D Blueprint** reflect live ML risk colors).
   - Clicking any predicted fault or root-cause sensor in **ML Health** triggers a `focusPartRequest` that opens **Digital Twin** directly on that exact component.
   - **Export Snapshot (JSON)** downloads the active telemetry frame, alert log, and vehicle specs at any time.

---

## Console Screens & Keyboard Shortcuts

| Key | Tab Label | Screen File | What It Shows |
| :---: | :--- | :--- | :--- |
| `0` | **Digital Twin** | `DigitalTwinScreen.tsx` | Interactive **3D CAD** / **2D Blueprint** cutaway, vehicle specs, playback speed (0.1x–2.0x), part health list, fault injection, and part explanations with live sensors. |
| `1` | **Propulsion** | `PropulsionScreen.tsx` | Chamber pressure, thrust, turbopump vibration or solid motor grain burnback, ignition overlay, TVC gimbal servo, purge matrix, and thermal heatmap link. |
| `2` | **Structural** | `StructuralScreen.tsx` | Hull axial strain, fairing acoustic SPL octaves, pyroshock SRS, stage separation clearance, and base heat shield temperatures. |
| `3` | **Avionics** | `AvionicsScreen.tsx` | Dynamically scaled flight corridor, 3D attitude sphere, flight computer RTOS load, RF band-aware Smith chart, and **Missile CEP / Rocket Payload Separation**. |
| `4` | **Power & Safety** | `ElectricalSafetyScreen.tsx` | 28V DC bus strip chart, multi-pack battery gauges, TMR triplex sensor voting, live alert log, payload enclosure/FTS matrix, and throttle/TVC trim scrubbers. |
| `5` | **Quad View** | `MultiWallMatrixScreen.tsx` | 2×2 command wall combining TV-01, TV-02, TV-03, and TV-04 summaries in one view with quick-open buttons. |
| `6` | **All Sensors** | `MultiWallMatrixScreen.tsx` | Searchable, subsystem-filtered live sensor matrix strictly locked to the active vehicle's propulsion mode. |
| `7` | **ML Health** | `MLHealthScreen.tsx` | Vehicle Health Score, Anomaly Detection chart, Softmax Fault Classifier, +30s Trend Forecast, Root-Cause Sensor Ranking, and FastAPI backend connector. |

**Quick Tool Shortcuts**: `C` Launch Checklist · `F` Fuel/Grain Heatmap · `L` Flight Log (FDR) · `Esc` Close open modal.

---

## Vehicle-Accurate Avionics (Rocket vs. Missile)

The **Avionics** screen (`AvionicsScreen.tsx`) adapts every chart and label strictly to `frame.rocketProfile.vehicleClass`:

| Panel | Orbital Rocket (`ROCKET`) | Guided Missile (`MISSILE`) |
| :--- | :--- | :--- |
| **Header Strip** | Closed-Loop Orbital guidance (`targetOrbitName`) & Range Safety | Tactical guidance (`guidanceMode`) & FTS status |
| **03.1 Corridor** | Gravity Turn → Orbital Insertion (scaled to `targetOrbitAltitudeKm`) | Boost–Midcourse–Terminal envelope (scaled to `targetRangeKm`) |
| **03.2 3D Attitude** | Wireframe rocket with payload fairing, interstage ring & engine bell | Wireframe missile with ogive nose, forward canards & cruciform tail fins |
| **03.3 Compute** | Triplex Orbital Flight Computer (RTOS) | Dual-Lockstep Missile FCC & Seeker Loop |
| **03.4 RF Smith Chart** | Dynamically derives band (`S`/`C`/`X`/`Ku`/`Ka`-Band) from `rfFrequencyGhz` — Ground Station Lock | Dynamically derives band from `rfFrequencyGhz` — Encrypted Tactical Datalink & Seeker Downlink |
| **03.5 Final Phase** | **Payload Separation Vectors** (polar radial velocity & azimuth, spring symmetry) | **Target Intercept & CEP Accuracy** (bullseye reticle, scatter cluster, seeker lock, miss distance in m) |

---

## 3D CAD & 2D Digital Twin

- **Procedural 3D Builder** (`src/cad/buildVehicleCadModel.ts` + `src/cad/aerospaceMaterials.ts`): Generates geometry directly from the active vehicle profile — switching between rocket fairings, liquid tanks, turbopumps, regenerative engine bells, solid rocket motor cases, and finned guided missile airframes.
- **Interactive Controls** (`CadModelViewport3D.tsx`):
  - Render modes: **Cutaway**, **Solid**, **Wire**, **X-Ray**.
  - **Explode** slider (0–100%) for inspecting internal stage stacks.
  - Camera presets: **ISO**, **Side**, **Nozzle**, **Nose**, plus **Spin** turntable toggle.
  - Hover & click raycast picking synced with the right-hand engineering explanation and sensor list.
  - Live animated impellers, gyro rings, seeker gimbal, TVC nozzle stroke, tank fill levels, and exhaust plume.
  - Automatic software-WebGL detection and fallback notice if WebGL is unavailable.

---

## Real-Time ML Health Detection Models

Implemented inside `src/hooks/useMlHealthEngine.ts` (types in `src/types/mlHealth.ts`), the **On-Device ML Engine** runs three complementary models directly in the browser with zero external server required:

### 1. Multivariate Anomaly Detector (Autoencoder-Style Residual Scorer)
- Computes standardized residuals (`z`-scores) across propulsion, turbopump vibration/void fraction/bearing heat (or solid motor pressure/joint temp/burn rate), chamber wall temp, nozzle vibration, interstage strain, fairing acoustic SPL, DC bus voltage, TMR discrepancy, and corridor deviation `σ`.
- Calculates multivariate reconstruction error (**MSE**) and maps it through a calibrated sigmoid function to **Anomaly Probability (`2%–99%`)** with an early-warning gate at **`52%`**.
- Ranks the top **6 root-cause sensors** by percentage contribution to the total squared error.

### 2. Multi-Class Fault Classifier (Softmax Scoring Network)
- Scores 7 mutually exclusive classes using physics-aware weighted feature evidence (automatically disabling liquid turbopump fault classes on Solid Rocket Motors):
  - `NOMINAL` — Nominal Operation
  - `PUMP_CAVITATION` — Turbopump Cavitation → maps to `fuel_pump`
  - `HARD_START` — Ignition Hard Start → maps to `combustion_chamber` (or `solid_grain`)
  - `NOZZLE_EROSION` — Nozzle Thermal Erosion → maps to `nozzle_tvc`
  - `STRUCTURAL_BUCKLING` — Structural Strain / Max-Q Load → maps to `interstage_airframe`
  - `POWER_BUS_SAG` — Power Bus Sag / Drain → maps to `electrical_fts`
  - `SENSOR_CORRIDOR_FAULT` — Sensor Drift / Corridor Deviation → maps to `avionics_gnc`
- Applies **softmax normalization** to output confidence percentages summing to `100%` and computes a **Vehicle Health Score (`4%–100%`)**.

### 3. Trend & Time-to-Threshold Forecaster (+30 s)
- Maintains a rolling window (last 26 samples) per key metric:
  - Main Bus Voltage (`LOW` limit `22.0 V`)
  - Interstage Strain (`HIGH` limit `maxStructuralStrainUe`)
  - Turbopump Bearing Temp (`HIGH` limit `125 °C`) or Solid Field Joint Temp (`85 °C`)
  - Chamber Wall Temp (`HIGH` limit `1050 K`)
- Fits an ordinary least-squares linear trend with residual RMSE confidence bands projected **+0s → +30s**.
- Estimates **ETA to Threshold** (in seconds, up to 180 s) when a metric trends toward its critical limit.

### UI Feedback Controls (ML Health Screen)
- **Color 3D/2D Twin**: Toggle whether ML part risk scores override Digital Twin part highlighting (amber at `≥ 45%`, red at `≥ 72%`).
- **Auto-Log**: Toggle automatic rate-limited insertion of ML early warnings into the Alert Log.

---

## Attaching a Python ML Backend (FastAPI / Flask)

You can replace or augment the on-device scorer with a real trained model (PyTorch, TensorFlow, scikit-learn, XGBoost) in minutes:

1. Open the **ML Health** tab (`7`) and click **Starter Code** to copy the ready-to-run `ml_server.py`.
2. Install dependencies & run the server:
   ```bash
   pip install fastapi uvicorn numpy scikit-learn pydantic
   uvicorn ml_server:app --host 0.0.0.0 --port 8000 --reload
   ```
3. Paste `http://localhost:8000/predict` in the **Attach Python ML Backend** input and click **Test & Connect**.
4. If the server disconnects or times out (1.6 s timeout), the HUD automatically falls back to the **On-Device ML Engine**.

### Request Payload (`POST /predict`)

```json
{
  "rocket_id": "rkt-cryo-aethelgard-9",
  "propulsion_mode": "CRYOGENIC",
  "phase_id": "MAX_Q",
  "met_seconds": 82.4,
  "values": {
    "chamber_pressure_bar": 248.5,
    "radial_displacement_um": 41.2,
    "structural_strain_microstrain": 520,
    "main_bus_voltage_v": 28.1,
    "sensor_voting_discrepancy_pct": 0.4
  }
}
```

### Expected Response Schema

```json
{
  "health_score": 94.0,
  "anomaly_probability": 6.5,
  "anomaly_error": 0.21,
  "predicted_fault": "NOMINAL",
  "confidence_pct": 92.0,
  "part_risk_scores": {
    "fuel_pump": 0.12,
    "interstage_airframe": 0.18,
    "electrical_fts": 0.04,
    "avionics_gnc": 0.05
  },
  "recommended_action": "Nominal flight envelope."
}
```

---

## Default Fleet & Propulsion Modes

7 pre-configured vehicles ship in `src/data/rocketProfiles.ts` (you can also create, edit, and delete custom vehicles in the lobby):

| Vehicle ID | Class | Propulsion Mode |
| :--- | :--- | :--- |
| `rkt-cryo-aethelgard-9` | Rocket | Cryogenic (LH2 + LOX) |
| `rkt-semicryo-valkyrie-m1` | Rocket | Semi-Cryogenic (RP-1 + LOX) |
| `rkt-solid-vanguard-srb` | Rocket | Solid Motor (HTPB / AP) |
| `rkt-liquid-hyperion-4` | Rocket | Liquid Storable (Aerozine / N2O4) |
| `msl-solid-kestrel-bmd` | Missile | Solid Motor |
| `msl-solid-trident-tb` | Missile | Solid Motor |
| `msl-liquid-viper-hyp` | Missile | Liquid Storable |

---

## Tech Stack & Design System

- **Frontend**: React 19, TypeScript 7, Vite 8
- **Styling**: Tailwind CSS v4 (`@tailwindcss/vite`), light metallic-gray & army-green drafting palette (`#eaf0ec` canvas, `#ffffff` cards, `#d3dcd6` borders, `#4c7433` army green primary accent, `#17201c` ink)
- **Typography**: **Space Grotesk** (headings), **Inter** (UI & prose), **JetBrains Mono** (tabular live sensor readings & keys)
- **Motion & Icons**: `motion` v12 (`motion/react` with `reducedMotion="user"`), `lucide-react`
- **3D Rendering**: `three` (`OrbitControls`, `RoomEnvironment`, procedural PBR aerospace materials)

---

## Project Structure

```text
/
├── index.html                           # Entry HTML + Google Fonts (Space Grotesk, Inter, JetBrains Mono)
├── package.json                         # Dependencies and scripts
├── vite.config.ts                       # Vite configuration
└── src/
    ├── main.tsx                         # React root mount
    ├── index.css                        # Light army-green & metallic-gray Tailwind v4 theme tokens
    ├── App.tsx                          # Mission Lobby / Console shell, 2-bar header, Tools menu, routing
    ├── cad/
    │   ├── aerospaceMaterials.ts        # Procedural PBR metal, carbon, insulation & edge materials
    │   └── buildVehicleCadModel.ts      # Procedural 3D rocket & missile CAD geometry builder
    ├── data/
    │   ├── rocketProfiles.ts            # Fleet definitions & physics/limit parameters
    │   └── telemetrySpec.ts             # Sensor catalog, part specs, graphs, phases, propulsion specs
    ├── types/
    │   └── mlHealth.ts                  # Shared ML prediction, forecast, and FastAPI schema types
    ├── hooks/
    │   ├── useTelemetryEngine.ts        # Physics engine, flight phases, faults, alerts & FDR black-box log
    │   └── useMlHealthEngine.ts         # On-device 3-model ML engine + FastAPI connector + twin risk merge
    └── components/
        ├── MissionSelectLobby.tsx       # Mission selector with animated class/fuel filters & blueprints
        ├── HudPanel.tsx                 # Reusable rounded telemetry card with status & inspect action
        ├── CadModelViewport3D.tsx       # Three.js interactive CAD viewer (cutaway/explode/presets/picking)
        ├── LaunchChecklistSidebar.tsx   # Non-scrolling launch readiness checklist drawer
        ├── FuelHeatmapModal.tsx         # 2D spatial fuel / solid grain thermal heatmap analyzer
        ├── FlightLogModal.tsx           # Flight log & black-box FDR recorder modal
        ├── BatteryAndAlertOverlay.tsx   # Multi-pack battery gauges & live alert log panel/modal
        ├── AcousticVibrationHeatmapOverlay.tsx
        ├── GraphInspectModal.tsx        # Expanded graph & parameter spec inspector
        ├── SaasRocketWorkspaceModal.tsx # Vehicle builder & telemetry link studio
        ├── ui/
        │   └── MotionPrimitives.tsx     # SpotlightCard, BlurReveal, FadeCard motion components
        └── screens/
            ├── DigitalTwinScreen.tsx    # TV0: 3D/2D cutaway + part health + fault simulator
            ├── PropulsionScreen.tsx     # TV1: Engine/motor dynamics & purge matrix
            ├── StructuralScreen.tsx     # TV2: Strain, acoustics, pyroshock & stage clearance
            ├── AvionicsScreen.tsx       # TV3: Adaptive Rocket/Missile GNC, RF Smith & CEP/Payload
            ├── ElectricalSafetyScreen.tsx # TV4: Power bus, battery packs, TMR voting & trim
            ├── MultiWallMatrixScreen.tsx # TV5 (Quad View) & TV6 (All Sensors matrix)
            └── MLHealthScreen.tsx       # TV7: Real-time ML health dashboard & FastAPI connector
```

---

## Getting Started

```bash
# Install dependencies
npm install

# Start the development server (port 3000)
npm run dev

# Type-check with TypeScript
npm run lint

# Build for production
npm run build
```

---

## License

Apache-2.0
