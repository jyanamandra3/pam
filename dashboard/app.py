from flask import Flask, render_template, jsonify, request, url_for
import sqlite3
import sys
from pathlib import Path
from flask import send_from_directory
from datetime import date


BASE_DIR = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(BASE_DIR))

from config_loader import Config
from database import DB_PATH, init_db

cfg = Config()
init_db()
SNAPSHOT_DIR = BASE_DIR / "data" / "snapshots"
PROCESSED_DIR = Path(cfg.pending_processed_folder).resolve()

# Serve /data/snapshots images
app = Flask(
    __name__,
    static_url_path="/data",
    static_folder="data"
)


# ============================================================
# DB helper
# ============================================================

def query(sql, args=()):
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    rows = con.execute(sql, args).fetchall()
    con.close()
    return [dict(r) for r in rows]


# ============================================================
# ROUTES
# ============================================================

@app.route("/snapshots/<path:filename>")
def snapshots(filename):
    return send_from_directory(SNAPSHOT_DIR, filename)


@app.route("/snapshots/processed/<path:filename>")
def processed_snapshot(filename):
    return send_from_directory(PROCESSED_DIR, filename)


def snapshot_url(stored_path):
    if not stored_path:
        return None
    path = (BASE_DIR / stored_path).resolve()
    for directory, endpoint in (
        (SNAPSHOT_DIR.resolve(), "snapshots"),
        (PROCESSED_DIR, "processed_snapshot"),
    ):
        if path.is_relative_to(directory) and path.is_file():
            return url_for(endpoint, filename=path.relative_to(directory).as_posix())
    return None


@app.route("/")
def index():
    return render_template(
        "index.html", counter_day=date.today().isoformat(),
        video_time=cfg.time_mode == "video", basements=cfg.parking_basements,
        ramps=cfg.parking_ramps
    )


# ============================================================
# LIVE (vehicles inside)
# ============================================================

@app.route("/api/live")
def live():

    rows = query("""
        SELECT plate, entry_time
        FROM sessions
        WHERE exit_time IS NULL
        ORDER BY entry_time DESC
    """)

    return jsonify(rows)


# ============================================================
# HISTORY (search + date filter)
# ============================================================

@app.route("/api/history")
def history():

    plate = request.args.get("plate", "")
    start = request.args.get("start", "")
    end   = request.args.get("end", "")

    sql = """
        SELECT plate, entry_time, exit_time, duration,
               status, snapshot_full,snapshot_crop
        FROM sessions
        WHERE 1=1
    """

    args = []

    if plate:
        sql += " AND plate LIKE ? "
        args.append(f"%{plate}%")

    if start:
        sql += " AND entry_time >= ? "
        args.append(start)

    if end:
        sql += " AND entry_time <= ? "
        args.append(end + "T23:59:59")

    sql += " ORDER BY id DESC LIMIT 500"

    rows = query(sql, args)
    for row in rows:
        row["snapshot_full_url"] = snapshot_url(row["snapshot_full"])
        row["snapshot_crop_url"] = snapshot_url(row["snapshot_crop"])
    return jsonify(rows)


# ============================================================
# METRICS
# ============================================================

def parking_metrics(day):
    if not cfg.parking_basements:
        return [], []

    rows = query("""
        SELECT UPPER(camera) AS name,
               COALESCE(SUM(CASE camera_type WHEN 'ENTRY' THEN total WHEN 'EXIT' THEN -total END), 0) AS net,
               COALESCE(SUM(total), 0) AS total,
               COALESCE(SUM(CASE WHEN day = ? THEN total END), 0) AS daily
        FROM counters
        GROUP BY UPPER(camera)
    """, (day,))
    crossings = {row["name"]: row for row in rows}
    ramp_metrics = []
    ramp_balance = {basement["name"]: 0 for basement in cfg.parking_basements}
    for ramp in cfg.parking_ramps:
        entries = [crossings[camera] for camera in ramp["entry_cameras"] if camera in crossings]
        exits = [crossings[camera] for camera in ramp["exit_cameras"] if camera in crossings]
        net = sum(row["total"] for row in entries) - sum(row["total"] for row in exits)
        ramp_balance[ramp["destination"]] += net
        if ramp["source"] is not None:
            ramp_balance[ramp["source"]] -= net
        ramp_metrics.append(dict(
            name=ramp["name"],
            from_level=ramp["source"],
            to_level=ramp["destination"],
            forward=sum(row["daily"] for row in entries),
            reverse=sum(row["daily"] for row in exits)
        ))

    parking = []
    for basement in cfg.parking_basements:
        cameras = basement["cameras"]
        if cfg.parking_ramps:
            net = ramp_balance[basement["name"]]
        else:
            net = sum(row["net"] for name, row in crossings.items() if cameras is None or name in cameras)
        occupied = max(0, basement["opening_occupied"] + net)
        parking.append(dict(
            name=basement["name"],
            capacity=basement["capacity"],
            available_slots=max(0, basement["capacity"] - occupied)
        ))
    return parking, ramp_metrics


@app.route("/api/metrics")
def metrics():

    day = request.args.get("day") or date.today().isoformat()
    sql = """
        SELECT camera_type, SUM(total) AS total, SUM(recognized) AS recognized
        FROM counters
        WHERE day = ?
    """
    excluded = sorted(cfg.ramp_only_cameras)
    if excluded:
        placeholders = ", ".join("?" for _ in excluded)
        sql += f" AND UPPER(camera) NOT IN ({placeholders})"
    counters = query(sql + " GROUP BY camera_type", (day, *excluded))
    totals = {row["camera_type"]: row for row in counters}
    entry = totals.get("ENTRY", {})
    total_entry = entry.get("total", 0)
    total_exit = totals.get("EXIT", {}).get("total", 0)
    recognized = entry.get("recognized", 0)
    site_cameras = [camera for camera in cfg.cameras if camera["name"].upper() not in cfg.ramp_only_cameras]
    entry_camera_count = sum(camera["type"] == "ENTRY" for camera in site_cameras)
    exit_camera_count = sum(camera["type"] == "EXIT" for camera in site_cameras)

    # ------------------------------------------------
    # currently inside (live, not day filtered)
    # ------------------------------------------------
    inside = query("""
        SELECT COUNT(*) as c
        FROM sessions
        WHERE exit_time IS NULL
    """)[0]["c"]


    # ------------------------------------------------
    # metrics
    # ------------------------------------------------
    missed = total_entry - recognized

    accuracy = round(
        (recognized / total_entry * 100), 2
    ) if total_entry else 0

    parking, ramps = parking_metrics(day)

    return jsonify(dict(
        total_entry=total_entry,
        total_exit=total_exit,
        recognized=recognized,
        missed=missed,
        inside=inside,
        accuracy=accuracy,
        entry_camera_count=entry_camera_count,
        exit_camera_count=exit_camera_count,
        parking=parking,
        ramps=ramps
    ))


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5080,
        debug=False
    )
