import json
import signal
import sys
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
import cv2
import numpy as np
import torch

from logging.handlers import RotatingFileHandler

from config_loader import Config
from pipeline import Line, CameraPipeline
from database import init_db
from pending_ocr_worker import PendingOCRWorker


cfg = Config()

cams = []
video_writer = None
pending_ocr_worker = None
stop_requested = False


# ============================================================
# LOGGING SETUP
# ============================================================

def setup_logging():

    log_dir = "data/logs"
    os.makedirs(log_dir, exist_ok=True)

    # --------------------------------------------------------
    # MAIN APPLICATION LOGGER
    # --------------------------------------------------------

    app_log_file = os.path.join(
        log_dir,
        "surveillance.log"
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    # Console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Application log
    file_handler = RotatingFileHandler(
        app_log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=10
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # --------------------------------------------------------
    # SYSTEM MONITOR LOGGER
    # --------------------------------------------------------

    system_logger = logging.getLogger(
        "system_monitor"
    )

    system_logger.setLevel(logging.INFO)

    system_log_file = os.path.join(
        log_dir,
        "system_monitor.log"
    )

    system_handler = RotatingFileHandler(
        system_log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=10
    )

    system_handler.setFormatter(formatter)

    system_logger.addHandler(system_handler)
    system_logger.propagate = False

    # -------------------------
    # STREAM HEALTH LOGGER
    # -------------------------

    stream_logger = logging.getLogger("stream_health")
    stream_logger.setLevel(logging.INFO)

    stream_log_file = os.path.join(
        log_dir,
        "stream_health.log"
    )

    stream_handler = RotatingFileHandler(
        stream_log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=10
    )

    stream_handler.setFormatter(formatter)

    stream_logger.addHandler(stream_handler)
    stream_logger.propagate = False

    return system_logger, stream_logger



# ============================================================
# SYSTEM MONITOR THREAD
# ============================================================

def start_system_monitor(system_logger):

    def monitor():

        system_logger.info(
            "System monitor started"
        )

        while True:

            try:

                cpu = psutil.cpu_percent(
                    interval=1
                )

                memory = psutil.virtual_memory().percent

                system_logger.info(
                    f"CPU: {cpu:.1f}% | "
                    f"RAM: {memory:.1f}%"
                )

                if cpu > 90:

                    system_logger.warning(
                        f"High CPU usage: {cpu:.1f}%"
                    )

                if memory > 85:

                    system_logger.warning(
                        f"High Memory usage: {memory:.1f}%"
                    )

                time.sleep(29)

            except Exception:

                system_logger.exception(
                    "System monitor crashed"
                )

                time.sleep(5)

    thread = threading.Thread(
        target=monitor,
        daemon=True,
        name="SystemMonitor"
    )

    thread.start()


# ============================================================
# SHUTDOWN HANDLER
# ============================================================

def shutdown(*_):

    logging.info(
        "Shutdown requested"
    )

    global video_writer
    global pending_ocr_worker

    # --------------------------------------------------------
    # Stop Pending OCR Worker
    # --------------------------------------------------------

    if pending_ocr_worker:

        try:

            logging.info(
                "Stopping Pending OCR Worker"
            )

            pending_ocr_worker.stop()

        except Exception:

            logging.exception(
                "Error stopping Pending OCR Worker"
            )

    # --------------------------------------------------------
    # Release camera pipelines
    # --------------------------------------------------------

    for c in cams:

        try:

            logging.info(
                f"Releasing camera: {c.name}"
            )

            c.release()

        except Exception:

            logging.exception(
                "Error releasing camera"
            )

    # --------------------------------------------------------
    # Release video writer
    # --------------------------------------------------------

    if video_writer:

        try:

            logging.info(
                "Releasing video writer"
            )

            video_writer.release()

        except Exception:

            logging.exception(
                "Error releasing video writer"
            )

    # --------------------------------------------------------
    # OpenCV cleanup
    # --------------------------------------------------------

    try:

        cv2.destroyAllWindows()

    except Exception:

        logging.exception(
            "Error destroying OpenCV windows"
        )

    logging.info(
        "Application stopped cleanly"
    )

    sys.exit(0)


# ============================================================
# SIGNAL HANDLERS
# ============================================================

def request_shutdown(*_):
    global stop_requested
    stop_requested = True


signal.signal(
    signal.SIGINT,
    request_shutdown
)

signal.signal(
    signal.SIGTERM,
    request_shutdown
)

def capture_and_track(cam):
    try:
        return cam.capture_and_track()
    except Exception:
        logging.exception(f"Error tracking vehicles on {cam.name}")
        return None


# ============================================================
# MAIN
# ============================================================

def main():

    global cams
    global video_writer
    global pending_ocr_worker
    executor = None

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    #system_logger = setup_logging()
    system_logger, stream_logger = setup_logging()

    # --------------------------------------------------------
    # System monitor
    # --------------------------------------------------------

    start_system_monitor(system_logger)

    # --------------------------------------------------------
    # Startup information
    # --------------------------------------------------------

    logging.info(
        "======================================"
    )

    logging.info(
        "ANPR Surveillance System Starting"
    )

    logging.info(
        f"Mode: {'DEV' if cfg.is_dev else 'PROD'}"
    )

    logging.info(
        f"Headless: {cfg.headless}"
    )

    logging.info(
        "======================================"
    )

    try:

        if cfg.cpu_threads is not None:
            torch.set_num_threads(cfg.cpu_threads)
            cv2.setNumThreads(1)

        # ====================================================
        # DATABASE
        # ====================================================

        init_db()

        logging.info(
            "Database initialized"
        )

        # ====================================================
        # PENDING OCR WORKER
        # ====================================================

        if cfg.pending_ocr_enabled:

            logging.info(
                "Starting Pending OCR Worker"
            )

            logging.info(
                f"Pending OCR folder: "
                f"{cfg.pending_ocr_folder}"
            )

            logging.info(
                f"Processed OCR folder: "
                f"{cfg.pending_processed_folder}"
            )

            logging.info(
                f"Pending OCR retry interval: "
                f"{cfg.pending_ocr_retry_interval} minutes"
            )

            pending_ocr_worker = PendingOCRWorker(
                cfg
            )

            logging.info(
                "Pending OCR Worker started"
            )

        else:

            logging.info(
                "Pending OCR Worker disabled"
            )

        # ====================================================
        # LINE CONFIGURATION
        # ====================================================

        if not cfg.cameras:
            logging.info("No cameras configured")
            return

        with open(cfg.line_config) as f:
            lines = json.load(f)

        for camera in cfg.cameras:
            if camera["line"] not in lines:
                raise ValueError(
                    f'{camera["name"]}: missing calibration line {camera["line"]!r} '
                    f'in {cfg.line_config}'
                )

        if cfg.input_type == "rtsp":
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
            )

        for camera in cfg.cameras:
            if stop_requested:
                return
            cams.append(CameraPipeline(
                camera["name"],
                camera["source"],
                Line(*lines[camera["line"]]["line"]),
                cfg,
                stream_logger,
                camera_type=camera["type"],
                count_only=camera["name"].upper() in cfg.ramp_only_cameras
            ))

        logging.info(
            "Camera pipelines initialized"
        )

        logging.info(
            "Pipeline running"
        )

        # ====================================================
        # COMBINED VIDEO WRITER
        # ====================================================

        if cfg.save_output_video:

            os.makedirs(
                cfg.output_dir,
                exist_ok=True
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            width, height = cfg.output_resolution

            combined_height = (
                height * len(cams)
            )

            output_path = os.path.join(
                cfg.output_dir,
                "combined_output.mp4"
            )

            video_writer = cv2.VideoWriter(
                output_path,
                fourcc,
                cfg.output_fps,
                (
                    width,
                    combined_height
                )
            )

            logging.info(
                f"Recording combined output → "
                f"{output_path}"
            )

        # ====================================================
        # MAIN LOOP
        # ====================================================

        if len(cams) > 1 and not torch.cuda.is_available():
            executor = ThreadPoolExecutor(max_workers=2)

        while not stop_requested:

            if executor is None:
                tracked_frames = map(capture_and_track, cams)
            else:
                tracked_frames = executor.map(capture_and_track, cams)

            frames = []
            for cam, tracked in zip(cams, tracked_frames):
                frame = None
                if tracked is not None:
                    try:
                        frame = cam.process(tracked)
                    except Exception:
                        logging.exception(f"Error inside {cam.name} pipeline")
                frames.append(frame)

            if all(cam.finished for cam in cams):
                for cam in cams:
                    if cam.ocr_worker is not None:
                        cam.ocr_worker.q.join()
                break

            if all(frame is None for frame in frames):
                time.sleep(0.01)
                continue

            if cfg.headless and video_writer is None:
                continue

            # Keep each camera in a fixed slot, including when a feed is unavailable.
            width, height = cfg.output_resolution
            tiles = []
            for frame in frames:
                if frame is None:
                    frame = np.zeros((height, width, 3), dtype=np.uint8)
                elif frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, cfg.output_resolution)
                tiles.append(frame)
            combined = np.vstack(tiles)

            # ------------------------------------------------
            # DEV GUI
            # ------------------------------------------------

            if not cfg.headless:

                cv2.imshow(
                    "ANPR MONITOR",
                    combined
                )

                if cv2.waitKey(1) == 27:

                    logging.info(
                        "ESC pressed. Exiting."
                    )

                    break

            # ------------------------------------------------
            # SAVE COMBINED VIDEO
            # ------------------------------------------------

            if video_writer:

                video_writer.write(
                    combined
                )

    except Exception:

        logging.exception(
            "Fatal error in main loop"
        )

    finally:

        if executor is not None:
            executor.shutdown()
        shutdown()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
