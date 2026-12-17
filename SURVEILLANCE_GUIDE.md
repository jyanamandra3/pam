# Parking surveillance project guide

The application monitors vehicle crossings, reads number plates, and records how long recognized vehicles stay on site. Configure the cameras in [config.json](config.json). Each camera runs its own capture, detection, and tracking pipeline. All cameras write to the same SQLite database, which the Flask dashboard reads.

## From the original project to the current setup

1. **Original system.** The app ran one fixed entry pipeline and one fixed exit pipeline. It already used YOLO tracking, plate detection, OCR, and SQLite vehicle sessions.
2. **Dynamic cameras.** We moved camera definitions into `input.cameras`, added named daily counters, and kept compatibility with the earlier two-camera config and database records.
3. **Workspace and calibration.** We moved the project directly into `pam`, beside the clips, models, and virtual environment. The calibration tool now reads the camera list and can save a line for one named camera or for all configured views.
4. **Crossing preview.** We made the cyan tracking dot more visible, moved it to the center of the bounding box, and made the preview distinguish a counted crossing from an unread plate. If the point lands exactly on the line, the tracker keeps its last known side until the point moves off the line.
5. **Frame processing.** We enabled capture and tracking for up to two cameras at a time on CPU, removed redundant frame copying and resizing, and reduced per-frame logging. A four-camera recording test improved from 2.39 to 2.74 FPS per feed, about 15%.
6. **Dashboard corrections.** We fixed the processed-date picker and image links. The labels now distinguish open sessions, unmatched exits, and the percentage of entry crossings that produced a plate reading.
7. **Parking capacity.** We added basement names, capacities, and starting occupancy in the config. The dashboard estimates available slots from crossing counts, including crossings with unread plates.
8. **Ramps.** We added directional links between levels. Ramp crossings move occupancy between basements, and the dashboard shows counts in both directions without adding internal movements to the site totals.
9. **Local access.** We switched the dashboard to port 5080 after confirming that macOS AirPlay returned a 403 response on the old `localhost:5000` address.

## Project files

The previous version started exactly one entry pipeline and one exit pipeline. The application now starts one pipeline for each object in `input.cameras`. The camera name identifies the feed in logs, snapshots, and daily counters. The camera type determines whether the pipeline writes an entry event or an exit event. For example, a camera named `NORTH_GATE` can write entry events if its type is `ENTRY`.

| File | Change |
| --- | --- |
| [config.json](config.json) | Defines cameras, basement capacities, starting occupancy, and ramp connections. |
| [config_loader.py](config_loader.py) | Validates camera definitions, resolves relative video paths, accepts RTSP URLs, and translates legacy two-camera configurations into a list. |
| [main.py](main.py) | Loads the configured lines, creates the pipelines in list order, and processes them in one loop. Keeps each camera in a fixed slot in the combined display and recording. |
| [pipeline.py](pipeline.py) | Uses the camera name for counters and the camera type for event routing. Reads video files through the end and keeps live-stream capture and reconnection in the background. |
| [pending_ocr_worker.py](pending_ocr_worker.py) | Retains the camera name and type when retrying OCR. Reads pending files created under the old two-camera naming scheme. |
| [database.py](database.py) | Adds the camera type to daily counter rows and assigns types to historical `ENTRY` and `EXIT` rows. The existing session records and table layout are preserved. |
| [dashboard/app.py](dashboard/app.py) | Calculates site totals, ramp crossings and basement availability, and serves history images. |
| [dashboard/templates/index.html](dashboard/templates/index.html) | Displays parking availability, both directions of each ramp, site totals, and session history. |
| [ocr_worker.py](ocr_worker.py), [plate_grammar.py](plate_grammar.py) | Run the existing OCR and interpret raw text using the Indian plate grammar. |
| [calibrate_lines.py](calibrate_lines.py) | Opens configured camera sources and saves the selected line under each camera's calibration key. Can calibrate a single named camera. |
| [requirements.txt](requirements.txt) | Lists Flask and Google Cloud Vision, which the existing dashboard and OCR code import. |

The project files now sit directly under `pam`, alongside `media/`, `models/`, and `venv/`. The existing YOLO detection, tracking, OCR models, and Indian plate parsing are used by each pipeline.

## How a frame becomes an event

```mermaid
flowchart TD
    A[config.json and calibrated lines] --> B[One CameraPipeline per camera]
    B --> C[Read frame and track vehicles with YOLO]
    C --> D{Vehicle crosses the calibrated line}
    D -->|Yes| E[Increment this camera's daily total]
    E --> Q{Site camera}
    Q -->|Yes| F[Crop vehicle and detect plate]
    F --> G[Queue OCR and parse plate text]
    G -->|Recognized| H[Increment this camera's recognized count]
    H --> I[Open entry session or match an exit]
    G -->|Failed after configured attempts| J[Write a role-specific failure record]
    G -->|Network error with saved crop| K[Queue image for pending OCR retry]
    K --> L[Retry with Google Vision]
    L -->|Recognized| H
    E --> M[(SQLite)]
    I --> M
    J --> M
    M --> N[Flask dashboard]
    N --> O[Site totals and plate sessions]
    N --> P[Ramp flows and basement availability]
```

1. **Start and capture.** `main.py` initializes the database and optional pending OCR worker. It reads each camera's two-point calibration line and creates one `CameraPipeline` per camera. For video files, the main loop reads frames in sequence and waits for queued OCR work when all files finish. For RTSP, each camera runs a background capture thread that keeps the latest frame and reconnects after repeated read failures. The main loop calls each camera in configuration order.
2. **Detect, track, and count.** YOLO tracks vehicles independently in each feed. The cyan dot marks the geometric midpoint of the vehicle's bounding box. When that point moves from one side of the calibrated line to the other, the pipeline counts a crossing. Each tracked ID is counted once within that camera's track state. The camera type in the config assigns the entry or exit role.
3. **Route the count and read the plate.** A ramp-only camera writes its crossing count for flow and occupancy. A site camera also crops the vehicle, detects its plate, and submits a sufficiently confident plate crop for OCR. `ocr.engine` selects the local CRNN model or Google Vision. Both engines feed their output through the existing Indian plate parser. A crossing contributes to the total even when OCR cannot read the plate.
4. **Update the session.** A recognized entry opens a session. A recognized exit closes the latest open session for that plate and stores the elapsed time. An exit with no matching open session is stored as `ENTRY_MISSED`. Persistent plate or OCR failures follow the existing failure paths. When a network error leaves a saved crop available, pending OCR can retry it with Google Vision. The pending filename carries the source camera's name and role.
5. **Display and record.** In development mode, the OpenCV window shows the combined feeds unless headless mode is enabled. With recording enabled, the app writes a vertical stack to `data/output/combined_output.mp4` under the default settings. An unavailable or completed feed uses a blank slot while other feeds continue. The Flask dashboard runs in a separate process and reads SQLite.

## Counters, sessions, and dashboard

The default database is `data/surveillance.db`. Both processes use `SURVEILLANCE_DB` if it is set. Use the same value for surveillance and the dashboard.

- **Counters** are keyed by camera name and day. Each row stores total crossings, recognized crossings, and camera type. A removed camera's historical counters remain in the relevant day's totals. Keep a camera name tied to the same role so its history remains meaningful.
- **Sessions** store plate text, entry and exit timestamps, duration, status, and the existing OCR and snapshot fields. Sessions match by recognized plate across cameras. Per-camera recognition counts are crossing events, so one vehicle can contribute more than once if it crosses multiple cameras' lines.
- **Timestamps** use `time.video_start` plus the clip position in video mode, or the current IST clock in live mode. The counter day follows the machine's current date when the counter is written. Replaying a clip against the same database records new crossings.

| Dashboard value | Calculation |
| --- | --- |
| Total Entry | Sum of daily site entry crossings |
| Total Exit | Sum of daily site exit crossings |
| Entry Plates Read | Sum of daily recognized counts from site entry cameras |
| Unread Entry Plates | Total Entry minus Entry Plates Read |
| Entry Plate Read Rate | Entry Plates Read divided by Total Entry. This measures how often OCR returned a plate, without checking its accuracy against the image. |
| Open Sessions | Sessions with no exit timestamp, independent of the selected day |
| Available Parking Slots | Basement capacity minus estimated occupancy from cumulative entry and exit crossings |
| Entry and exit cameras | Number of configured site cameras of each type |
| Ramp Crossings | Forward and reverse crossing counts per ramp for the selected processed day |

The dashboard uses `/api/metrics`, `/api/live`, and `/api/history`. The `Processed on` picker controls the counter day and defaults to today. History timestamps represent the event time, including the configured video start when using clip timestamps. The history displays `ENTRY_MISSED` records as `Unmatched exit` when the plate read at exit had no matching open session.

### Basement parking availability

Edit `parking.basements` in `config.json` to add basements or change their capacities. The current configuration defines Basement 1 with eight slots and an opening occupancy of two. With an empty counter database, that gives six available slots. Set a basement's `opening_occupied` to the number of vehicles already parked when counting began. The default is zero.

When `parking.ramp_enabled` is false, a single basement can omit `cameras` to use all crossings. For multiple basements, set each basement's `cameras` to the names of the entry and exit cameras that serve it. Assign each camera to at most one basement.

Each entry increases estimated occupancy, and each exit decreases it. The estimate includes unread plates and unmatched exits, and the metrics date picker does not change it. Availability is bounded between zero and capacity. Use a separate database for test clips if live availability should reflect only basement traffic.

### Counting by ramp

Set `parking.ramp_enabled` to `true` and define each connection in `parking.ramps`. The supplied configuration uses R1 between the entrance and Basement 1, with the existing directional cameras. To add Basement 2, add its name and capacity in `parking.basements`, add its directional feeds in `input.cameras`, and append a ramp such as this to `parking.ramps`.

```json
{
  "name": "R2",
  "from": "Basement 1",
  "to": "Basement 2",
  "entry_cameras": ["R2_DOWN"],
  "exit_cameras": ["R2_UP"]
}
```

- Use `null` for `from` on a ramp that starts at the entrance. Other ramp endpoints are basement names.
- Configure `entry_cameras` with type `ENTRY` for traffic from `from` toward `to`. Configure `exit_cameras` with type `EXIT` for the reverse direction. Each camera must observe its assigned direction and belong to one ramp. Overlapping views counting the same lane can inflate totals.
- The destination gains an occupied slot when a vehicle goes forward. If the source is another basement, it loses an occupied slot. A reverse crossing applies the opposite changes. Parking uses the ramp mappings in this mode.
- The dashboard shows both directions for each ramp on the selected day. Site entry, site exit, and plate sessions use separate gate cameras when configured, or the entrance ramp cameras for directions without a separate gate.

For example, one car crossing R1 from the entrance takes a B1 slot. If it continues down R2, B1 regains that slot and B2 gives up one slot. The site still recorded one entry. When the car returns up R2, occupancy moves back to B1.

Restart surveillance and the dashboard after changing the topology. Existing counters follow the current camera-to-ramp mapping. Use new camera names or a fresh database if a camera is repurposed for a different ramp.

## Configure and run from `pam`

The current config assigns these four sources to R1. The configured role determines the event type.

| Camera | Role | Source | Calibration key |
| --- | --- | --- | --- |
| `ENTRY_1` | Entry | `media/exit-east.mp4` | `entry_1` |
| `ENTRY_2` | Entry | `media/entry-south.mp4` | `entry_2` |
| `EXIT_1` | Exit | `media/entry-north.mp4` | `exit_1` |
| `EXIT_2` | Exit | `media/exit-west.mp4` | `exit_2` |

To add another camera, append an object like this to `input.cameras` and supply its video file.

```json
{
  "name": "ENTRY_3",
  "type": "ENTRY",
  "source": "media/entry3.mp4",
  "line": "entry_3"
}
```

| Setting | Meaning |
| --- | --- |
| `name` | Unique camera identifier. Use letters, digits, underscores, or hyphens, starting with a letter or digit. Names must be unique regardless of case. |
| `type` | `ENTRY` or `EXIT`. |
| `source` | File path relative to `pam`, absolute file path, or a stream URL depending on the input mode. |
| `line` | Key in the calibration JSON named by `models.line_config`. Multiple cameras can reference a line key if its pixel coordinates fit each view. |

The top-level `input.type` applies to the whole list. For live cameras, set it to `rtsp`, give every camera its RTSP URL, and set `time.mode` to `live`. Older configs can continue using `entry` and `exit` for video or `rtsp_entry` and `rtsp_exit` for RTSP. Remove a camera by deleting its object. Restart both processes after editing the configuration.

The midpoint-based lines live in `models/entry_exit_lines.json`. If you swap a clip, add a different view, or move a camera, check that its line fits the new view and recalibrate if needed.

```sh
venv/bin/python calibrate_lines.py
```

Click two points across the lane where you want the midpoint of a vehicle's box to trigger a crossing, then press **S** or **Q** to save each line. The script writes `models/entry_exit_lines.json` with the default configuration. To calibrate just one camera, pass its name, for example `venv/bin/python calibrate_lines.py ENTRY_3`.

Run these commands in separate terminals from `pam`.

```sh
venv/bin/python main.py
```

```sh
venv/bin/python dashboard/app.py
```

Open [the dashboard](http://127.0.0.1:5080/). Stop the dashboard with **Ctrl+C** in its terminal. Stop surveillance with **Esc** in the OpenCV window or **Ctrl+C** in the surveillance terminal. Logs are written under `data/logs/`. When enabled, snapshots are stored under `data/snapshots/` in camera-named folders, and retried crops move from `data/pending_ocr/` into `data/processed_ocr/`.

The supplied configuration uses local CRNN for regular OCR and enables the separate Google Vision retry worker. For a local-only run without Vision credentials, keep `ocr.engine` set to `crnn` and set `pending_ocr.enabled` to `false`.

The supplied configuration uses two PyTorch threads for CPU inference through `runtime.cpu_threads` and disables per-frame debug output through `runtime.verbose_logs`. On CPU, the app runs capture and vehicle tracking for up to two cameras concurrently, then applies crossing and plate logic in configuration order. The live preview updates as frames finish processing. `runtime.output_fps` controls the exported video's playback rate.

## Troubleshooting and repeatable tests

| Symptom | What to check |
| --- | --- |
| A vehicle has a box but does not count | Watch the cyan midpoint. Tracking must see it on both sides of the line. If the car first appears past the line, place the line farther along the visible lane. |
| The preview says counted and also says `PLATE UNREAD` | The crossing was counted. Plate detection or OCR could not produce a plate string. |
| There are open sessions and unmatched exits | The exit must match an open entry by plate text. The sample entry and exit clips show different vehicles, and the OCR can also return a string that differs from the visible plate. |
| Replaying the clips doubles counts and history | Each replay writes new records into the selected database. For a single-run test, use a fresh database for the surveillance and dashboard processes. |
| Starting occupancy or capacity looks out of date | Restart the dashboard process so it rereads the configuration. Restart surveillance as well after camera or ramp changes. |
| Access is denied at the old port 5000 | Use `127.0.0.1:5080`. On this Mac, the old localhost address reached AirPlay. |
| The preview runs below the configured export FPS | Preview speed depends on tracking and processing throughput. The export FPS sets the recording's playback speed. |

For an isolated test, run the two commands from `pam` in separate terminals. Use a fresh filename for each replay. For the four supplied clips, one test run previously produced two entry crossings, two exit crossings, and four history rows.

```sh
SURVEILLANCE_DB=data/demo-run-01.db venv/bin/python main.py
```

```sh
SURVEILLANCE_DB=data/demo-run-01.db venv/bin/python dashboard/app.py
```

## Verification

| Check | Result |
| --- | --- |
| 2 entry + 2 exit, 3 entry + 2 exit, and 2 entry + 3 exit | Passed with separate clips and controlled detection/OCR results. Verified per-camera counters, dashboard aggregation, combined recording, and sessions. |
| Existing data and restart | Verified that the legacy counter migration preserves totals and repeated initialization preserves records. |
| Supplied clips and models | Verified midpoint crossings with real YOLO on all four clips in the mapping used during that test. CRNN returned text, including misreads on the sample plates. |
| Parking and ramps | Verified an eight-slot basement, independent counts for two basements, forward and reverse transfers, and site totals that exclude internal transfers. The R2 tests used controlled counts. |
| Dashboard and local access | Verified history snapshots and HTTP 200 for the dashboard page and metrics endpoint on port 5080. |
| Existing test scripts | Plate grammar script and pending-worker startup/shutdown test passed. Named and legacy pending OCR retries were also checked with a simulated Vision response. |
| Live site | RTSP configuration loading passed. Live RTSP transport, live Google Vision requests, and physical R2 ramp feeds remain unverified. |
