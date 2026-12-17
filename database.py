import sqlite3
import logging
from pathlib import Path
from datetime import datetime, date
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent

DB_PATH = PROJECT_ROOT / os.getenv(
    "SURVEILLANCE_DB",
    "data/surveillance.db"
)

# DB_PATH = Path("data/surveillance.db")

print(DB_PATH.resolve())
# ============================================================
# CONNECT
# ============================================================

def connect():

    return sqlite3.connect(DB_PATH)


# ============================================================
# INIT
# ============================================================

def init_db():

    DB_PATH.parent.mkdir(exist_ok=True)

    with connect() as con:

        # ====================================================
        # sessions table (UPDATED: snapshot_path added)
        # ====================================================
        con.execute("""
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT,
            entry_time TEXT,
            exit_time TEXT,
            duration REAL,
            status TEXT,

            -- Entry Information
            entry_vehicle_conf REAL,
            entry_plate_conf REAL,
            entry_ocr_conf REAL,
            entry_vehicle_crop TEXT,
            entry_plate_crop TEXT,
            entry_ocr_raw_output TEXT,

            -- Exit information
            exit_vehicle_conf REAL,
            exit_plate_conf REAL,
            exit_ocr_conf REAL,
            exit_vehicle_crop TEXT,
            exit_plate_crop TEXT,
            exit_ocr_raw_output TEXT,

            -- Existing snapshot fields
            snapshot_full TEXT,
            snapshot_crop TEXT
        )
        """)

        # ====================================================
        # DAY-WISE persistent counters
        # ====================================================
        con.execute("""
        CREATE TABLE IF NOT EXISTS counters(
            camera TEXT,
            day TEXT,
            total INTEGER DEFAULT 0,
            recognized INTEGER DEFAULT 0,
            camera_type TEXT,
            PRIMARY KEY(camera, day)
        )
        """)
        # Acquire SQLite's write lock before checking the legacy schema.
        con.execute("BEGIN IMMEDIATE")
        columns = con.execute("PRAGMA table_info(counters)").fetchall()
        if not any(column[1] == "camera_type" for column in columns):
            con.execute("ALTER TABLE counters ADD COLUMN camera_type TEXT")
        con.execute("""
            UPDATE counters SET camera_type = camera
            WHERE camera_type IS NULL AND camera IN ('ENTRY', 'EXIT')
        """)


# ============================================================
# ENTRY
# ============================================================

# def insert_entry(plate, entry_time, full_path=None, crop_path=None,status="IN"):

#     with connect() as con:

#         con.execute("""
#             INSERT INTO sessions
#             (plate, entry_time, exit_time, duration, status,
#              snapshot_full, snapshot_crop)
#             VALUES (?, ?, NULL, NULL, ?, ?, ?)
#         """, (plate, entry_time, status,full_path, crop_path))

#         logging.info(
#             f"✅ DB ENTRY INSERTED | Plate: {plate} | Status: {status} | Time: {entry_time}"
#         )
def insert_entry(
    plate,
    entry_time,
    full_path=None,
    crop_path=None,
    status="IN",
    vehicle_conf=None,
    plate_conf=None,
    vehicle_crop_path=None,
    ocr_raw_output=None,
    ocr_conf=None
):

    try:

        with connect() as con:

            con.execute("""
                INSERT INTO sessions
                (
                    plate,
                    entry_time,
                    exit_time,
                    duration,
                    status,

                    entry_vehicle_conf,
                    entry_plate_conf,
                    entry_ocr_conf,
                    entry_vehicle_crop,
                    entry_plate_crop,
                    entry_ocr_raw_output,

                    snapshot_full,
                    snapshot_crop
                )
                VALUES (
                    ?, ?, NULL, NULL, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?
                )
            """, (
                plate,
                entry_time,
                status,

                vehicle_conf,
                plate_conf,
                ocr_conf,
                vehicle_crop_path,
                crop_path,
                ocr_raw_output,

                full_path,
                crop_path
            ))

        logging.info(
            f"✅ DB ENTRY INSERTED | "
            f"Plate={plate} | "
            f"Status={status} | "
            f"VehicleConf={vehicle_conf} | "
            f"PlateConf={plate_conf} | "
            f"OCRConf={ocr_conf} | "
            f"EntryTime={entry_time}"
        )

    except Exception:

        logging.exception(
            f"❌ DB ENTRY FAILED | "
            f"Plate={plate} | "
            f"Status={status}"
        )


# def insert_exit(plate, exit_time, full_path=None, crop_path=None, status="PLATE_NOT_DETECTED_EXIT"):

#     with connect() as con:

#         con.execute("""
#             INSERT INTO sessions
#             (plate, entry_time, exit_time, duration, status,
#              snapshot_full, snapshot_crop)
#             VALUES (?, NULL, ?, NULL, ?, ?, ?)
#         """, (plate, exit_time, status, full_path, crop_path))

#         logging.info(
#             f"✅ DB EXIT INSERTED | Plate: {plate} | Status: {status} | Time: {exit_time}"
#         )


def insert_exit(
    plate,
    exit_time,
    full_path=None,
    crop_path=None,
    status="PLATE_NOT_DETECTED_EXIT",
    vehicle_conf=None,
    plate_conf=None,
    vehicle_crop_path=None,
    ocr_raw_output=None
):

    try:

        with connect() as con:

            con.execute("""
                INSERT INTO sessions
                (
                    plate,
                    entry_time,
                    exit_time,
                    duration,
                    status,

                    exit_vehicle_conf,
                    exit_plate_conf,
                    exit_vehicle_crop,
                    exit_plate_crop,
                    exit_ocr_raw_output,

                    snapshot_full,
                    snapshot_crop
                )
                VALUES (
                    ?, NULL, ?, NULL, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?
                )
            """, (
                plate,
                exit_time,
                status,

                vehicle_conf,
                plate_conf,
                vehicle_crop_path,
                crop_path,
                ocr_raw_output,

                full_path,
                crop_path
            ))

        logging.info(
            f"✅ DB EXIT INSERTED | "
            f"Plate={plate} | "
            f"Status={status} | "
            f"VehicleConf={vehicle_conf} | "
            f"PlateConf={plate_conf} | "
            f"ExitTime={exit_time}"
        )

    except Exception:

        logging.exception(
            f"❌ DB EXIT FAILED | "
            f"Plate={plate} | "
            f"Status={status}"
        )
# ============================================================
# EXIT (duration calc)
# ============================================================

def close_session(
    plate,
    exit_time,
    full_path=None,
    crop_path=None,
    status_override=None,
    vehicle_conf=None,
    plate_conf=None,
    vehicle_crop_path=None,
    ocr_raw_output=None,
    ocr_conf=None
):

    try:

        with connect() as con:

            cur = con.execute("""
                SELECT id, entry_time
                FROM sessions
                WHERE plate=?
                  AND exit_time IS NULL
                ORDER BY id DESC
                LIMIT 1
            """, (plate,))

            row = cur.fetchone()

            # ==========================================
            # NORMAL EXIT
            # ==========================================

            if row:

                session_id, entry_time_str = row

                entry_dt = datetime.fromisoformat(entry_time_str)
                exit_dt = datetime.fromisoformat(exit_time)

                duration = (
                    exit_dt - entry_dt
                ).total_seconds()

                status = (
                    status_override
                    if status_override
                    else "OK"
                )

                con.execute("""
                    UPDATE sessions
                    SET
                        exit_time=?,
                        duration=?,
                        status=?,

                        exit_vehicle_conf=?,
                        exit_plate_conf=?,
                        exit_ocr_conf=?,
                        exit_vehicle_crop=?,
                        exit_plate_crop=?,
                        exit_ocr_raw_output=?,

                        snapshot_full=COALESCE(
                            snapshot_full,
                            ?
                        ),

                        snapshot_crop=COALESCE(
                            snapshot_crop,
                            ?
                        )

                    WHERE id=?
                """, (
                    exit_time,
                    duration,
                    status,

                    vehicle_conf,
                    plate_conf,
                    ocr_conf,
                    vehicle_crop_path,
                    crop_path,
                    ocr_raw_output,

                    full_path,
                    crop_path,

                    session_id
                ))

                logging.info(
                    f"✅ [EXIT][DB] "
                    f"Plate={plate} | "
                    f"Status={status} | "
                    f"VehicleConf={vehicle_conf} | "
                    f"PlateConf={plate_conf} | "
                    f"OCRConf={ocr_conf} | "
                    f"Session Closed Successfully | "
                    f"Duration={duration:.0f}s"
                )

            # ==========================================
            # ENTRY MISSED
            # ==========================================

            else:

                status = (
                    status_override
                    if status_override
                    else "ENTRY_MISSED"
                )

                con.execute("""
                    INSERT INTO sessions
                    (
                        plate,
                        entry_time,
                        exit_time,
                        duration,
                        status,

                        exit_vehicle_conf,
                        exit_plate_conf,
                        exit_vehicle_crop,
                        exit_plate_crop,
                        exit_ocr_raw_output,

                        snapshot_full,
                        snapshot_crop
                    )
                    VALUES (
                        ?, NULL, ?, NULL, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?
                    )
                """, (
                    plate,
                    exit_time,
                    status,

                    vehicle_conf,
                    plate_conf,
                    vehicle_crop_path,
                    crop_path,
                    ocr_raw_output,

                    full_path,
                    crop_path
                ))

                logging.warning(
                    f"⚠ [EXIT][DB] "
                    f"Plate={plate} | "
                    f"Status={status} | "
                    f"Reason=ENTRY_MISSED | "
                    f"New Record Created"
                )

    except Exception:

        logging.exception(
            f"❌ [DB ERROR] "
            f"close_session() | "
            f"Plate={plate}"
        )
# ============================================================
# COUNTERS
# ============================================================

def _today():
    return date.today().isoformat()


def increment_counter(camera, camera_type=None):

    if camera_type is None and camera in ("ENTRY", "EXIT"):
        camera_type = camera

    with connect() as con:
        con.execute("""
            INSERT INTO counters(camera, day, camera_type, total)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(camera, day)
            DO UPDATE SET total = counters.total + 1,
                          camera_type = COALESCE(counters.camera_type, excluded.camera_type)
        """, (camera, _today(), camera_type))


def increment_recognized(camera, camera_type=None):

    if camera_type is None and camera in ("ENTRY", "EXIT"):
        camera_type = camera

    with connect() as con:
        con.execute("""
            INSERT INTO counters(camera, day, camera_type, recognized)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(camera, day)
            DO UPDATE SET recognized = counters.recognized + 1,
                          camera_type = COALESCE(counters.camera_type, excluded.camera_type)
        """, (camera, _today(), camera_type))


def get_counter(camera):

    with connect() as con:
        cur = con.execute("""
            SELECT total
            FROM counters
            WHERE camera=? AND day=?
        """, (camera, _today()))

        row = cur.fetchone()
        return row[0] if row else 0