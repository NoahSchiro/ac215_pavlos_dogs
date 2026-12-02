# Gaze Maze · Application Design

This design describes the MS4 implementation on the [`milestone4` branch](https://github.com/NoahSchiro/ac215_pavlos_dogs/tree/milestone4).

Gaze Maze lets players guide Pavlos toward a piece of cheese using gaze or arrow keys. Players can solve a maze solo or race a friend on a shared board. The browser runs the gaze model on webcam frames and can personalize its predictions with a short calibration. The race server validates direction commands, synchronizes both boards and decides the winner.

## 1. Interface and primary user flows

The MS1 proposal records the original interface as two text mockups and an accompanying architecture diagram. Its *Application Mock Design* describes the calibration and maze screens.

> **User Interface 1:** Calibration screen. The user is guided through a set of on-screen points; a frame is captured at each one and used to fit the per-user model.
>
> **User Interface 2:** Maze screen. The user steers a ball to the exit using gaze alone, with a win condition and a completion time.

![MS1 proposal diagram: Cloud Storage and a CDN deliver the app bundle and weights to the user's browser, where webcam capture, eye landmark detection, ONNX inference and a local ridge calibration produce a predicted gaze point](../proposal/assets/arch.png)

*Figure 1. The diagram from the MS1 mock design section. It shows the planned browser-side gaze pipeline. In the cloud serving setup, nginx on Cloud Run delivers the app and Cloud Storage delivers the model (§2).* [Proposal source](../proposal/main.typ)

The implemented game replaces the ball with Pavlos, gives the destination a visible marker, a piece of cheese, and offers a new maze after a win.

![Milestone 2 browser screenshot showing Pavlos in the upper-right corner, cheese in the lower-left corner, and a Back to Home button below the maze](assets/ms2-running-app.png)

*Figure 2. The running MS2 maze at localhost:8080. The board shows the player and destination. The MS2 version used keyboard controls while gaze control was in development.* [MS2 report](https://github.com/NoahSchiro/ac215_pavlos_dogs/blob/2d4bebd69721bb69e5306ad6d8047161601d4182/MS2_deliverables/MS2_report.md)

### Calibrate and play solo

![MS4 home screen with Maze and Calibration entry points](assets/ms4-home.png)

*Figure 3. The player starts from Maze or Calibration.*

| Screen | What the player does | What the application shows or does |
| --- | --- | --- |
| Home | Selects **Calibration** and grants camera access. | The calibration screen reports camera readiness. If access fails, the player can retry or return home. |
| Calibration | Selects **Begin**, looks at each of nine targets, and presses Space at each target. | The screen enters full screen when available. A prompt under each target asks for Space. Each capture collects three frames paired with a known screen position. Escape cancels the session. |
| Home, after capture | Waits for **Calibration ready**. | The home screen shows processing progress while the browser predicts gaze for the samples, fits a ridge correction and saves it locally. The player can optionally select **Validate calibration** for a four-point accuracy check, which reports the remaining error by direction and at each target. |
| Maze | Selects **Maze → Single player**, waits for camera readiness, then selects **Start game**. | A status line reports model loading and tracking. A crosshair shows the estimated gaze point. A dashed outline around Pavlos marks the drive area. Looking at a spot inside it sends Pavlos toward the nearest cell he can reach. A held stare in the dotted ring just outside it pulls him toward that spot. Looking further away moves nothing, so the player can scan the maze. |
| Recenter | During solo play, wait for the gaze crosshair to appear. Look at **Look here to recenter** for about 1.6 seconds, click the strip, or press **R**. Then look steadily at Pavlos. | Pavlos holds still and a progress ring fills around him. **Done ✓** confirms that the correction has been applied. If steering appears stuck, **Stuck? Look at Recenter →** invites the player to start the same process. |
| Victory | Reaches the cheese and selects **Try Another Maze**. | The game displays **You found the cheese!** and offers another board. |

**Direct play and recovery.** A player can go directly from **Home → Maze → Single player → Start game**. The status line indicates whether a personal correction is active. After a page reload, **Verify saved camera** enables reuse of a compatible calibration. If the player resizes the calibrated window, gaze control pauses and the crosshair disappears. Restoring the original size and full-screen mode lets tracking resume. Arrow keys also control movement. [UI guide](../ui/README.md) · [Screen transitions](../ui/src/App.tsx) · [Maze controls and victory state](../ui/src/maze/Maze.tsx)

![Point 1 of 9 with the Space prompt directly below the cyan calibration target](assets/ms4-calibration.png)

*Figure 4. At point 1 of 9, the prompt below the target tells the player where to look and when to press Space.*

![Calibrated gaze tracking in the solo maze, with a crosshair over Pavlos and the Recenter strip on the right](assets/ms4-solo.png)

*Figure 5. The game reports “Tracking gaze with your calibration.” The dashed outline marks the drive area around Pavlos, and the Recenter strip is visible on the right.*

![An orange progress ring around Pavlos and the prompt “Now stare at Pavlos” on the right](assets/ms4-recenter.png)

*Figure 6. The strip reads “Now stare at Pavlos.” The orange ring shows progress while the player keeps looking at him.*

### Race a friend

| Screen | What the players do | What the application shows or does |
| --- | --- | --- |
| Race lobby | The host chooses **Maze → Race a friend → Create race**. | A four-letter code appears. The host waits while the browser prepares camera tracking. |
| Join | The guest opens **Maze → Race a friend**, enters the code and selects **Join**. | Each client receives the same maze. The race starts when the guest connects. |
| Active race | Both players steer by gaze or arrow keys. In a race, looking toward an edge of the screen moves Pavlos in that direction. | The board shows Pavlos and the opponent as a faded marker. Both clients render the positions sent by the server. |
| Result | One player reaches the cheese. | Both clients display the outcome. An opponent leaving or a lost connection produces a status message. |

Creating or joining a race requests full screen. If a verified calibration is active and the viewport no longer matches, gaze control pauses and arrow keys remain available. [Race screen](../ui/src/race/RaceScreen.tsx) · [Race tracking hook](../ui/src/gaze/useGazeTracking.ts)

![The host's race lobby shows a four-letter code and waits for a second player](assets/ms4-race-lobby.png)

*Figure 7. The host shares the room code with the guest.*

![An active race showing Pavlos and the faded opponent marker in adjacent cells](assets/ms4-race-active.png)

*Figure 8. The shared board after a keyboard move. The host and guest both received the same position update.*

Figures 4–6 were captured during local webcam gameplay and calibration on December 1, 2026. Figures 3, 7 and 8 were captured in local Chrome on the [November 30 walkthrough build](https://github.com/NoahSchiro/ac215_pavlos_dogs/commit/381ebed6ee60c5fd103314bb89f8389fe3e25244) with a simulated camera. The race walkthrough verified room creation and WebSocket synchronization using a keyboard move.

## 2. Solution architecture

Offline training produces a reusable ONNX model. During play, nginx serves the application and configuration. Each browser loads the model, runs inference and applies any compatible personal correction. Solo games keep board state in the browser. In a race, two browsers connect to one FastAPI service that owns the shared state.

```mermaid
flowchart TB
    D[Training datasets] --> T[Python training job]
    T -->|Exports ONNX model| H[Model host<br/>UI server or Cloud Storage]
    N[nginx UI server]
    X[Third-party hosts<br/>jsDelivr, Google model storage]
    H -->|Model bytes| B
    N -->|App bundle and config| B
    X -->|WASM runtimes, face landmarker| B
    B[Player browser<br/>webcam, inference, calibration, game]
    B <-->|Rooms, moves and state| R[FastAPI race service]
    P[Opponent browser] <-->|Moves and state| R
    B -.->|Aggregate telemetry| N
```

The player browser reads frames from the webcam and keeps the personal correction in IndexedDB. On Cloud Run, the telemetry lines that nginx logs go to Cloud Logging.

For local play, `docker compose up --build` serves the UI at `http://localhost:8080` and the race API at `http://localhost:8000`. The training container runs separately from gameplay: it sits behind a Compose profile and starts only with `docker compose up train`. The cloud deployment configuration supports serving the UI on Cloud Run, hosting weights in Cloud Storage and pointing the browser at a configured race service. Each race lives in one server process, so both players must reach the same instance. [Compose services](../docker-compose.yml) · [Race server deployment](../race_server/README.md) · [UI deployment](../deploy/README.md)

The browser fetches the ONNX Runtime Web and MediaPipe WebAssembly runtimes from jsDelivr and the face landmarker weights from Google's public model storage. OpenCV is part of the app bundle. Webcam frames and coordinates stay on the device. When enabled, telemetry sends aggregate tracking outcomes and timings to nginx, which writes structured logs. [Landmarker loader](../ui/src/vision/utils.ts) · [ONNX Runtime loader](../ui/src/vision/model.ts) · [Telemetry implementation](../ui/src/telemetry.ts)

## 3. Technical architecture

| Responsibility | Implementation and design choice |
| --- | --- |
| Train and export | Python dataset adapters prepare labeled samples. PyTorch trains GazeNet and the export module produces ONNX weights. A named tensor interface connects the Python pipeline to the web runtime. |
| Serve and configure | Vite builds the React and TypeScript application. nginx reads deployment settings at startup and exposes them through runtime configuration. The browser caches the parsed configuration for the page. |
| Acquire and preprocess frames | The camera hook manages the media stream. A canvas converts a gameplay frame to RGB. MediaPipe facial landmarks and OpenCV-based geometry support face and eye cropping. Normalization matches the training pipeline. |
| Run inference | ONNX Runtime Web uses its WebAssembly backend. The loader validates the model's input and output names and shares a model session across calls. A failed load clears the cached promise so a later attempt can retry. |
| Personalize predictions | Ridge regression fits the relationship between predicted gaze and known target positions. IndexedDB holds the fitted correction and compatibility information. Captured calibration images are released after processing. |
| Smooth the gaze point | The browser applies a compatible calibration and then a Kalman filter. Solo play adds any recenter correction. The crosshair and movement use the resulting point. |
| Steer in solo play | The point is measured from Pavlos. Inside the drive ellipse around him it snaps to the nearest cell he can reach through open walls, and he follows the shortest path there. In the pull ring around the ellipse only a 0.6-second stare moves him. Further out nothing moves. The solo board is 9 rows by 13 columns so that each cell is larger than typical gaze error. |
| Recover from drift | Recentering compares the median of five predictions with Pavlos's known position while the player stares at him. The shift is kept as an anchor that applies in full at that spot and fades with distance, with a floor so part of it applies everywhere. The browser keeps up to four anchors and caps the total shift. A stuck detector only suggests recentering. |
| Steer in a race | The point is measured from the screen centre. The middle zone yields no direction. Outside it, the dominant axis determines the direction sent to the server. |
| Coordinate a race | FastAPI exposes HTTP routes for room creation and inspection. A WebSocket per player carries moves and state. The server generates a 15 by 15 maze, holds rooms in memory, enforces walls and move timing, and decides the winner. It discards stale unjoined rooms during room creation and caps the number of rooms. |

The browser and Python implementations share a preprocessing contract across languages. Fixture-based parity tests compare browser preprocessing and model results with reference outputs. These checks matter because a crop or normalization mismatch can change the predicted gaze even when the exported weights load successfully. [Vision parity tests](../ui/src/vision/parity.test.ts) · [Model tests](../ui/src/vision/model.test.ts) · [Solo drive logic](../ui/src/maze/driveAssist.ts) · [Recentering](../ui/src/maze/recenter.ts) · [Race direction logic](../ui/src/maze/gazeDirection.ts) · [Game settings](../ui/src/config.ts)

## 4. End-to-end data flow

Training produces an ONNX file. When the browser initializes inference, it reads the model address from the UI server and downloads the weights from that address.

```mermaid
flowchart LR
    A[Labeled gaze<br/>samples] --> B[Dataset adapter<br/>and preprocessing]
    B --> C[Train, evaluate<br/>and export GazeNet]
    C --> H[Model host<br/>ONNX file]
    F[UI server<br/>/config.json] -->|modelUrl| G[Browser<br/>model loader]
    G -->|GET configured URL| H
    H -->|ONNX model bytes| G
```

The second runs in the browser for every webcam frame and continues through the race API when two players share a board.

```mermaid
flowchart TB
    V[Webcam RGB frame] --> P[Landmarks, pose checks and crops]
    P -->|Face and eye tensors| R[ONNX inference<br/>with the loaded model]
    P -.->|Unusable frame| X[No gaze input<br/>for this frame]
    R -->|Screen x and y| K[Calibrate and smooth]
    K -->|Solo| S1[Add recenter correction and<br/>pick a reachable cell near Pavlos]
    K -->|Race| S2[Map gaze to a direction]
    S2 --> CMD[Race movement command]
    KEY[Arrow key] --> CMD
    KEY -->|Solo| M1
    S1 --> M1[Local maze moves Pavlos<br/>and renders]
    CMD -->|move over WebSocket| A1[FastAPI validates the move<br/>and updates the room]
    A1 -->|state over WebSocket| M2[Both browsers<br/>render positions]
```

The repository contains adapters for MPIIFaceGaze and GazeCapture. The local training service shown in Compose unpacks MPIIFaceGaze. For a live frame, the model receives three float32 tensors named `face`, `left_eye` and `right_eye`. Its `prediction` output has shape `[1, 2]` for a single frame, representing horizontal and vertical screen fractions. A frame with no detected face yields a tracking status and no direction. Model delivery crosses the HTTP boundary once per loaded session; frame predictions return directly to the frontend in memory. [Dataset adapters](../model/src/data/) · [Model export](../model/src/training/export.py) · [Browser inference](../ui/src/vision/model.ts)

## 5. Runtime sequence diagrams

### Start a solo maze and steer

This sequence follows a player starting from a fresh page. "Web hosts" stands for three sources: nginx serves the app and `/config.json`, the configured model host serves the ONNX model at `modelUrl`, and the third-party hosts serve the WebAssembly runtimes and face landmarker. A saved, verified calibration can be applied during the frame loop. If calibration already loaded the model on this page, gameplay reuses that session.

```mermaid
sequenceDiagram
    actor Player
    participant UI as Browser UI
    participant Vision as Vision runtime
    participant Net as Web hosts
    Player->>UI: Open Gaze Maze
    UI->>Net: GET / and /config.json
    Net-->>UI: App and settings
    Player->>UI: Maze, Single player, allow camera
    Player->>UI: Start game
    UI->>Vision: Load landmarker and model
    opt Not yet loaded on this page
        Vision->>Net: GET runtimes and models
        Net-->>Vision: WASM, landmarker, ONNX
    end
    loop While tracking is active
        UI->>Vision: Predict gaze from frame
        alt Usable prediction
            Vision-->>UI: Screen x and y
            UI->>UI: Calibrate, smooth, add recenter correction
            UI->>UI: Pick a reachable cell near Pavlos
            UI-->>Player: Crosshair moves, Pavlos steps
        else Frame rejected
            Vision-->>UI: Drop reason
            UI-->>Player: Tracking status, Pavlos holds still
        end
        opt Player activates Recenter by gaze, click or R
            UI-->>Player: Pavlos says Stare at me
            Player->>UI: Hold gaze on Pavlos
            UI->>UI: Measure and store the gaze offset
        end
    end
```

[Maze screen lifecycle](../ui/src/maze/MazeScreen.tsx) · [Single-frame prediction and error handling](../ui/src/maze/predictFrame.ts)

### Create, join and play a race

The host creates the room over HTTP. Both players join over WebSocket and receive the same board. The diagram shows a move from the host. Either player can send moves once the race starts.

```mermaid
sequenceDiagram
    participant Host as Host browser
    participant API as FastAPI race service
    participant Guest as Guest browser
    Host->>API: POST /rooms
    API-->>Host: 201 with room code
    Host->>API: Connect to /rooms/{code}/ws
    API-->>Host: welcome and state with started=false
    Note over Host,Guest: Host shares code with guest
    Guest->>API: Connect to /rooms/{code}/ws
    API-->>Guest: welcome with maze and player ID
    API-->>Host: state with started=true
    API-->>Guest: state with started=true
    loop While the race is active
        Host->>Host: Convert gaze or keyboard input to a direction
        Host->>API: move with direction
        alt Valid move
            API->>API: Update position and check for winner
            API-->>Host: state with positions and winner
            API-->>Guest: state with positions and winner
        else Rejected move
            API-->>Host: rejected with reason
        end
    end
```

[Race screen](../ui/src/race/RaceScreen.tsx) · [FastAPI HTTP and WebSocket handlers](../race_server/app/main.py)

## 6. API and runtime contracts

### UI server

The UI server delivers the app, its configuration and optional telemetry. The local Compose UI is on port 8080.

| Caller and purpose | Method and resource | Request | Response |
| --- | --- | --- | --- |
| Browser loads runtime settings | `GET /config.json` | Empty body | `200` JSON with `modelUrl`, `telemetry`, `appVersion` and `raceServerUrl`. The browser parses the telemetry flag. An empty race server URL falls back to `http://localhost:8000` with the default build. |
| Browser loads model | `GET {modelUrl}` | Empty body. The default path is `/models/gazenet.onnx`. | Binary ONNX weights on success. A missing local file returns `404`; a model-load failure surfaces in the UI. |
| Health probe checks serving process | `GET /healthz` | Empty body | `200 text/plain` with `ok` followed by a newline. |
| Browser reports telemetry when enabled | `POST /t` | Query fields identify the event, page session, model and app version. A frame summary also carries counts, rates and latency. | `204` with an empty body. nginx writes a structured log entry. |

The local Compose container returns this configuration:

```json
{"modelUrl":"/models/gazenet.onnx","telemetry":"true","appVersion":"dev","raceServerUrl":""}
```

A telemetry beacon for the start of a session looks like this:

```text
POST /t?v=1&ev=start&sid=example&model=bundled&app=dev
```

**Inference contract.** The browser calls `predictGaze(landmarker, model, image, intrinsics)`. A successful call resolves to a screen fraction such as `{"x":0.72,"y":0.48}`. A rejected frame resolves to a reason such as `face_not_detected`. The gameplay caller uses that result to pause tracking for the frame. These calls run locally throughout play. [HTTP handlers](../ui/nginx/default.conf.template) · [Configuration parser](../ui/src/config.ts) · [Model interface](../ui/src/vision/model.ts)

### Race server

The local race service is on port 8000. The browser uses `raceServerUrl` for HTTP requests and derives `ws://` or `wss://` for the room connection. FastAPI exposes interactive HTTP documentation at `/docs`. The race service is the project's TF-approved backend for the browser-based gaze design. [Race server README](../race_server/README.md)

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /health` | Empty body | `200` JSON with `status: "ok"` and `rooms` (count). |
| `POST /rooms` | Empty body | `201` JSON, for example `{"code":"ABCD"}`. A server at capacity returns `503` with a JSON `detail`. |
| `GET /rooms/{code}` | Room code in the path | `200` JSON with `code`, `players` (count), `started` and `winner` (player ID or `null`). Unknown rooms return `404` with a JSON `detail`. |
| WebSocket `/rooms/{code}/ws` | The browser connects with the room code and sends JSON such as `{"type":"move","direction":"up"}`. Valid directions are `up`, `down`, `left` and `right`. | The server sends the JSON messages below. When an origin allowlist is configured, an unlisted origin receives HTTP `403` during the handshake. |

| WebSocket message from server | Fields and behavior |
| --- | --- |
| `welcome` | `player` is the assigned ID. `maze` contains `rows`, `cols`, `walls`, `start` and `cheese`. |
| `state` | `started`, `players` (player IDs mapped to cell coordinates) and `winner`. An example follows the table. |
| `rejected` | `reason` describes an invalid or disallowed move, such as `wall` or `too_fast`. The connection stays open. |
| `opponent_left` | Reports the other player's disconnect. |
| `error` | `reason` is `room_not_found`, `room_full` or `race_started`. The server closes with `4404` for an unknown room and `4409` for a full or started race. |

A `state` message during a race:

```json
{
  "type": "state",
  "started": true,
  "players": {"1": {"row": 0, "col": 1}, "2": {"row": 0, "col": 0}},
  "winner": null
}
```

[Server handlers](../race_server/app/main.py) · [TypeScript message contract](../ui/src/race/raceClient.ts)

## 7. Code organization

| Area | Where to look | Responsibility |
| --- | --- | --- |
| Frontend | [ui/](../ui/), [App.tsx](../ui/src/App.tsx), [calibration](../ui/src/calibration/), [maze](../ui/src/maze/), [race](../ui/src/race/) | Screen navigation, the calibration workflow, solo game state, and the multiplayer client and board. |
| Browser vision | [vision](../ui/src/vision/), [gaze](../ui/src/gaze/) | Camera and image preprocessing, local ONNX inference, smoothing and tracking status. |
| Race backend | [race_server/](../race_server/) | `app/main.py` registers routes and manages WebSockets, `app/game.py` manages room state and move rules, and `app/maze.py` generates the shared maze. |
| Serving and deployment | [nginx](../ui/nginx/), [deploy](../deploy/), [Compose](../docker-compose.yml) | Serve UI resources and runtime settings, configure deployment and wire local services together. |
| Data science | [data/](../data/), [model/src/data/](../model/src/data/), [model/src/training/](../model/src/training/), [train.py](../model/train.py) | Local training inputs, dataset adapters, model training, evaluation and artifact export. |
| Verification | [GitHub Actions workflow](../.github/workflows/ci.yml), [race API tests](../race_server/tests/test_api.py), [UI test settings](../ui/vite.config.ts) | CI builds the containers, lints and tests the React app, and runs the backend tests. The race API tests exercise room creation and a two-player game over WebSockets. |

In solo play, `MazeScreen` takes the gaze point from `predictMazeFrame`, adds any recenter correction and passes the point to `Maze`, where `decideDrive` picks the next step. In a race, `useGazeTracking` uses the same frame prediction pipeline and the race screen sends its screen-centre direction through `raceClient`. The server applies a command to the shared maze and returns state for both browsers to render. [Frame prediction](../ui/src/maze/predictFrame.ts) · [Solo drive logic](../ui/src/maze/driveAssist.ts) · [Race screen](../ui/src/race/RaceScreen.tsx) · [Room state and move rules](../race_server/app/game.py)

## 8. Testing and continuous integration

GitHub Actions runs on every pull request and every push to `master`. It lints each part (ruff, mypy, oxlint), builds the UI and all three Docker images, validates the Compose file, runs the automated tests and runs an end-to-end smoke test of the production UI image in headless Chrome. The model, race server and UI test jobs fail when coverage falls below 70%, and each run's summary page shows the coverage tables.

| Level | Where | Examples |
| --- | --- | --- |
| Unit | Model, race server and UI | Dataset adapters and metrics; maze generation and move rules; ridge calibration, drive assist, recentering and the Kalman filter. |
| Integration | Race server API, UI screens | A full two-player race over real HTTP and WebSocket calls, including rejected moves and refused origins. Whole-screen flows for home, calibration, solo maze and race, with the camera and server replaced by fakes. |
| System | Playwright smoke test (in CI), browser parity suite (run locally in Chrome) | The production UI image, driven from the home screen in headless Chrome, tracks a face shown to a fake webcam. Browser preprocessing and inference match the Python reference. |

The [README](../README.md#testing) lists the tools for each suite and the commands that reproduce CI locally. [CI workflow](../.github/workflows/ci.yml) · [Smoke test](../deploy/smoke-test.sh)
