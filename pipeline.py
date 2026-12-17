import cv2
import logging
import os
import torch
import threading

from ultralytics import YOLO
from database import (
    insert_entry,
    insert_exit,
    close_session,
    increment_counter,
    get_counter,
    increment_recognized
)
from ocr_worker import OCRWorker
import os
import time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
class Line:
    def __init__(self, p1, p2):
        self.p1 = tuple(p1)
        self.p2 = tuple(p2)
        self.A = p2[1] - p1[1]
        self.B = p1[0] - p2[0]
        self.C = p2[0]*p1[1] - p1[0]*p2[1]

    def dist(self, x, y):
        return self.A*x + self.B*y + self.C


class CameraPipeline:

    def __init__(self, name, src, line, cfg, stream_logger, camera_type=None, count_only=False):

        self.name = name
        self.camera_type = camera_type or name
        self.video_input = cfg.input_type == "video"
        self.finished = False
        self.src = src
        self.line = line
        self.cfg = cfg
        self.stream_logger = stream_logger

        self.cap = None

        self.latest_frame = None
        self.frame_lock = threading.Lock()

        self.capture_running = True
        self.capture_thread = None

        self.last_frame_time = 0
        self.capture_failures = 0

        self.reconnect_delay = 2.0

        self.vehicle_model = YOLO(cfg.vehicle_model)
        self.ocr_worker = None
        if not count_only:
            self.plate_model = YOLO(cfg.plate_model)
            self.ocr_worker = OCRWorker(
                cfg.google_cred,
                ocr_engine=cfg.ocr_engine,
                crnn_model_path=cfg.crnn_model,
                crnn_charset_path=cfg.crnn_charset,
                crnn_img_height=cfg.crnn_img_height,
                crnn_img_width=cfg.crnn_img_width
            )

        self.track_state = {}
        self.frame_idx = 0
        self.total_cross_count = get_counter(self.name)

        # ======================================
        # STREAM HEALTH MONITORING
        # ======================================

        self.stream_failed = False
        self.stream_failure_start = None
        self.last_stream_failure_log = None

        self.consecutive_read_failures = 0
        self.total_read_failures = 0

        if self.video_input:
            self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                self.cap.release()
                raise RuntimeError(f"[{self.name}] Cannot open video: {self.src}")
        else:
            self._open_stream()
            self.capture_thread = threading.Thread(
                target=self._capture_loop,
                name=f"{self.name}_RTSP_Capture",
                daemon=True
            )
            self.capture_thread.start()

        # ======================================
        # VIDEO WRITER (OPTIONAL)
        # ======================================

        # self.video_writer = None

        # if self.cfg.save_output_video:

        #     os.makedirs(self.cfg.output_dir, exist_ok=True)

        #     fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        #     output_path = os.path.join(
        #         self.cfg.output_dir,
        #         f"{self.name.lower()}_output.mp4"
        #     )

        #     width, height = self.cfg.output_resolution

        #     self.video_writer = cv2.VideoWriter(
        #         output_path,
        #         fourcc,
        #         self.cfg.output_fps,
        #         (width, height)
        #     )

    def _open_stream(self):

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        logging.info(
            f"[{self.name}] Opening RTSP stream..."
        )

        self.cap = cv2.VideoCapture(
            self.src,
            cv2.CAP_FFMPEG
        )

        if not self.cap.isOpened():

            logging.error(
                f"[{self.name}] Failed to open RTSP stream: {self.src}"
            )

            return False

        # Do not allow OpenCV to build a large frame queue.
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        logging.info(
            f"[{self.name}] RTSP stream connected"
        )

        self.capture_failures = 0

        return True

    def _capture_loop(self):

        logging.info(
            f"[{self.name}] RTSP capture thread started"
        )

        while self.capture_running:

            # ----------------------------------
            # Make sure stream is available
            # ----------------------------------

            if self.cap is None or not self.cap.isOpened():

                logging.warning(
                    f"[{self.name}] RTSP stream unavailable. "
                    f"Attempting reconnect..."
                )

                if not self._open_stream():
                    time.sleep(self.reconnect_delay)

                continue

            # ----------------------------------
            # Read frame
            # ----------------------------------

            ret, frame = self.cap.read()

            if not ret or frame is None:

                self.capture_failures += 1

                logging.warning(
                    f"[{self.name}] RTSP frame read failed "
                    f"(failure #{self.capture_failures})"
                )

                # After several consecutive failures,
                # force a complete reconnect.
                if self.capture_failures >= 5:

                    logging.warning(
                        f"[{self.name}] Too many RTSP read failures. "
                        f"Reconnecting..."
                    )

                    try:
                        self.cap.release()
                    except Exception:
                        pass

                    self.cap = None

                    time.sleep(self.reconnect_delay)

                else:
                    time.sleep(0.05)

                continue

            # ----------------------------------
            # Successful frame
            # ----------------------------------

            self.capture_failures = 0

            with self.frame_lock:
                self.latest_frame = frame
                self.last_frame_time = time.time()
    # ============================================================
    # TIMESTAMP
    # ============================================================

    def timestamp(self):

        if self.cfg.time_mode == "video":
            ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            return self.cfg.video_ms_to_ist(ms)
        else:
            return self.cfg.now_ist()
    # ============================================================
    # STREAM HEALTH
    # ============================================================

    def handle_stream_read_failure(self):

        now = self.cfg.now_ist()

        self.consecutive_read_failures += 1
        self.total_read_failures += 1

        # --------------------------------------
        # FIRST FAILURE
        # --------------------------------------

        if not self.stream_failed:

            self.stream_failed = True
            self.stream_failure_start = now
            self.last_stream_failure_log = now

            # logging.warning(
            #     f"[{self.name}] STREAM FRAME READ FAILED | "
            #     f"Consecutive failures="
            #     f"{self.consecutive_read_failures}"
            # )
            self.stream_logger.warning(
            f"[{self.name}] STREAM FRAME READ FAILED | "
            f"Consecutive failures="
            f"{self.consecutive_read_failures}"
        )

            return

        # --------------------------------------
        # CONTINUED FAILURE
        # --------------------------------------

        elapsed = (
            now - self.stream_failure_start
        ).total_seconds()

        # Log every configured interval
        log_interval = getattr(
            self.cfg,
            "stream_failure_log_interval",
            30
        )

        if (
            self.last_stream_failure_log is None
            or
            (
                now - self.last_stream_failure_log
            ).total_seconds() >= log_interval
        ):

            self.stream_logger.warning(
                f"[{self.name}] STREAM STILL UNAVAILABLE | "
                f"Duration={elapsed:.1f}s | "
                f"Consecutive failures="
                f"{self.consecutive_read_failures} | "
                f"Total failures="
                f"{self.total_read_failures}"
            )

            self.last_stream_failure_log = now

    def handle_stream_recovery(self):

        if not self.stream_failed:
            return

        now = self.cfg.now_ist()

        outage_duration = (
            now - self.stream_failure_start
        ).total_seconds()

        # logging.info(
        #     f"[{self.name}] STREAM RECOVERED | "
        #     f"Outage duration={outage_duration:.2f}s | "
        #     f"Failed reads="
        #     f"{self.consecutive_read_failures}"
        # )
        self.stream_logger.info(
        f"[{self.name}] STREAM RECOVERED | "
        f"Outage duration={outage_duration:.2f}s | "
        f"Failed reads="
        f"{self.consecutive_read_failures}"
    )

        self.stream_failed = False
        self.stream_failure_start = None
        self.last_stream_failure_log = None
        self.consecutive_read_failures = 0

    # ============================================================
    # CLEANUP
    # ============================================================

    def cleanup_tracks(self):

        dead = [
            tid for tid, s in self.track_state.items()
            if self.frame_idx - s["last_seen"] > self.cfg.cleanup_frames
        ]

        for tid in dead:
            del self.track_state[tid]

    # ============================================================
    # PROCESS
    # ============================================================

    def capture_and_track(self):

        if self.video_input:
            if self.finished:
                return None
            ret, frame = self.cap.read()
            if not ret:
                self.finished = True
                return None
        else:
            with self.frame_lock:
                if self.latest_frame is None:
                    return None
                frame = self.latest_frame.copy()
                frame_age = time.time() - self.last_frame_time
            if frame_age > 5:
                logging.warning(f"[{self.name}] Latest frame is {frame_age:.1f}s old")
                return None
        #print("Debug::::::  Vechile Entered Vechicle Detection")
        results = self.vehicle_model.track(
            frame,
            persist=True,
            conf=self.cfg.conf,
            classes=[self.cfg.class_id],
            device= DEVICE,
            imgsz=320,
            verbose=self.cfg.verbose_logs
        )[0]
        return frame, results

    def process(self, tracked=None):
        if tracked is None:
            tracked = self.capture_and_track()
        if tracked is None:
            return None

        frame, results = tracked
        self.frame_idx += 1

        if results.boxes.id is not None:

            for box, tid, conf in zip(
                results.boxes.xyxy,
                results.boxes.id,
                results.boxes.conf
            ):

                tid = int(tid)
                conf = float(conf)
                #print("Debug::::::  Vechile Detected with Confidence",conf)

                x1, y1, x2, y2 = map(int, box)
                midpoint = ((x1 + x2) // 2, (y1 + y2) // 2)
                dist = self.line.dist(*midpoint)

                s = self.track_state.setdefault(tid, {
                    "prev": dist,
                    "crossed": False,
                    "plate": None,
                    "last_seen": 0,
                    "db_written": False,
                    "processing": False,
                    "ocr_pending": False,
                    "plate_attempts": 0,
                    "plate_fail_saved": False
                })
                if self.cfg.verbose_logs:
                    print("Debug::::::  Live Tracker Status", s)
                # ============================
                # LINE CROSS
                # ============================
                #print("Debug::::::  Details",s["crossed"],"and",s["prev"],"and", dist)
                if not s["crossed"] and s["prev"] * dist < 0:
                    s["crossed"] = True
                    increment_counter(self.name, self.camera_type)
                    logging.info(f"{self.name} vehicle crossed (TID {tid})")
                    #print("Debug::::::  Live Tracker Status at line cross logic",s)
                if dist != 0:
                    s["prev"] = dist
                s["last_seen"] = self.frame_idx

                # ============================
                # AFTER CROSS → PLATE LOGIC
                # ============================

                if self.ocr_worker is not None and s["crossed"] and not s["processing"] and not s["db_written"] and not s["ocr_pending"]:
                    #print("Debug::::::  Live Tracker Status after line cross logic",s)
                    
                    s["plate_attempts"] += 1

                    padding = self.cfg.vehicle_crop_padding

                    crop_x1 = max(0, x1 - padding)
                    crop_y1 = max(0, y1 - padding)
                    crop_x2 = min(frame.shape[1], x2 + padding)
                    crop_y2 = min(frame.shape[0], y2 + padding)

                    #crop = frame[y1:y2, x1:x2]
                    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    pr = self.plate_model(crop)[0]
                    plate_detected = len(pr.boxes) > 0
                    plate_conf = None

                    if plate_detected:
                        plate_conf = float(pr.boxes[0].conf[0])


                    # ======================================
                    # PLATE DETECTED
                    # ======================================
                    #if pr.boxes:
                    #print("Plate box pre",pr.boxes[0].conf[0])
                    if plate_detected and plate_conf >= self.cfg.plate_conf_thres:
                        #print("Plate box",pr.boxes[0].conf[0])
                        #plate_conf = float(pr.boxes[0].conf[0])
                        px1, py1, px2, py2 = map(int, pr.boxes[0].xyxy[0])
                        plate_crop = crop[py1:py2, px1:px2]

                        ts_iso = self.timestamp().isoformat()
                        ts_str = self.timestamp().strftime("%Y%m%d_%H%M%S")

                        base_dir = "data/snapshots"
                        cam_dir = self.name.lower()
                        snapshot_dir = os.path.join(base_dir, cam_dir)
                        os.makedirs(snapshot_dir, exist_ok=True)

                        full_path = os.path.join(snapshot_dir, f"{self.name}_{tid}_{ts_str}_full.jpg")
                        crop_path = os.path.join(snapshot_dir, f"{self.name}_{tid}_{ts_str}_crop.jpg")
                        vehicle_crop_path = os.path.join(snapshot_dir,f"{self.name}_{tid}_{ts_str}_vehicle.jpg")

                        if self.cfg.save_snapshots:
                            cv2.imwrite(full_path, frame)
                            cv2.imwrite(crop_path, plate_crop)
                            cv2.imwrite(vehicle_crop_path,crop)

                    
                        def on_ocr_result(status,plate_text,raw_ocr,ocr_confidence,s=s,full_path=full_path,vehicle_crop_path=vehicle_crop_path,crop_path=crop_path,vehicle_conf=conf,plate_conf=plate_conf,tid=tid,ts_iso=ts_iso,ts_str=ts_str):

                            print("\n" + "=" * 70)
                            print(f"PIPELINE CALLBACK RECEIVED : {repr(plate_text)}")
                            print("=" * 70)

                            logging.info(
                                    f"[{self.name}] OCR CALLBACK RECEIVED | "
                                    f"Result={repr(plate_text)} | "
                                    f"Raw={repr(raw_ocr)} | "
                                    f"OCRConf={ocr_confidence} | "
                                    f"VehicleConf={vehicle_conf:.3f} | "
                                    f"PlateConf={plate_conf:.3f}"
                                )

                            # ======================================
                            # NETWORK ERROR
                            # ======================================

                            if status == "NETWORK_ERROR":

                                logging.error(f"[{self.name}] Google Vision unavailable.")
                                import shutil
                                #pending_filename = os.path.basename(crop_path)
                                pending_filename = (
                                    f"{self.name}_{tid}_{ts_str}"
                                    f"_VC{vehicle_conf:.3f}"
                                    f"_PC{plate_conf:.3f}"
                                    f"_{self.camera_type}_crop.jpg"
                                )
                                pending_path = os.path.join(
                                    self.cfg.pending_ocr_folder,
                                    pending_filename
                                )
                                moved = False

                                try:
                                    

                                    if os.path.exists(crop_path):

                                        shutil.move(crop_path,pending_path)
                                        moved = True

                                        logging.warning(f"[{self.name}] Pending OCR Saved -> {pending_filename}")

                                except Exception:

                                    logging.exception("Unable to move image to Pending OCR folder.")
                                if moved:
                                    s["processing"] = True
                                    s["db_written"] = True
                                    s["ocr_pending"] = False
                                 
                                else:
                                    logging.error("Failed to move crop to Pending OCR.")

                                return

                            # ======================================
                            # OCR SUCCESS
                            # ======================================
                            elif status == "SUCCESS":

                                s["plate"] = plate_text
                                logging.info(
                                    f"[{self.name}] OCR SUCCESS | Plate={plate_text} | Calling DB"
                                )

                                increment_recognized(self.name, self.camera_type)
                                if self.camera_type == "ENTRY":
                                    insert_entry(
                                        plate_text,
                                        ts_iso,
                                        full_path,
                                        crop_path,
                                        status="IN",
                                        vehicle_conf=vehicle_conf,
                                        plate_conf=plate_conf,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=raw_ocr,
                                        ocr_conf=ocr_confidence
                                    )
                                else:
                                    close_session(
                                        plate_text,
                                        ts_iso,
                                        full_path,
                                        crop_path,
                                        vehicle_conf=vehicle_conf,
                                        plate_conf=plate_conf,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=raw_ocr,
                                        ocr_conf=ocr_confidence
                                    )
                                s["ocr_pending"] = False
                                s["db_written"] = True
                                s["processing"] = True


                            # ======================================
                            # OCR FAILED
                            # ======================================
                            elif status == "OCR_FAILED":
                                s["ocr_pending"] = False
                                print("/n/n/n/n/n/n/nDebug ::::::: Plate Attempt",s["plate_attempts"],"/n/n/n/n/n/n/n")
                                if (s["plate_attempts"] >= self.cfg.plate_fail_max_attempts and not s["plate_fail_saved"]):
                                    print("/n/n/n/n/n/n/n In loop ::::::: Plate Attempt",s["plate_attempts"],"/n/n/n/n/n/n/n")

                                    # ---------- Move snapshot to FAILED folder ----------
                                    base_dir = "data/snapshots"
                                    fail_dir = f"{self.name.lower()}_failed"
                                    snapshot_dir = os.path.join(base_dir, fail_dir)
                                    os.makedirs(snapshot_dir, exist_ok=True)

                                    # Create new failed filenames
                                    failed_full_path = os.path.join(
                                        snapshot_dir,
                                        f"{self.name}_OCRFAIL_{ts_str}_full.jpg"
                                    )

                                    failed_crop_path = os.path.join(
                                        snapshot_dir,
                                        f"{self.name}_OCRFAIL_{ts_str}_crop.jpg"
                                    )
                                    failed_vehicle_crop_path = os.path.join(
                                        snapshot_dir,
                                        f"{self.name}_OCRFAIL_{ts_str}_vehicle.jpg"
                                    )

                                    # Move or rewrite snapshot if it exists
                                    if full_path and os.path.exists(full_path):
                                        os.replace(full_path, failed_full_path)

                                    if crop_path and os.path.exists(crop_path):
                                        os.replace(crop_path, failed_crop_path)

                                    if vehicle_crop_path and os.path.exists(vehicle_crop_path):
                                        os.replace(
                                            vehicle_crop_path,
                                            failed_vehicle_crop_path
                                        )

                                    logging.warning(
                                        f"[{self.name}] OCR FAILED | Calling DB"
                                    )

                                    # Insert into DB
                                    if self.camera_type == "ENTRY":
                                        insert_entry(
                                            None,
                                            ts_iso,
                                            failed_full_path,
                                            failed_crop_path,
                                            status="OCR_FAILED",
                                            vehicle_conf=vehicle_conf,
                                            plate_conf=plate_conf,
                                            vehicle_crop_path=failed_vehicle_crop_path,
                                            ocr_raw_output=raw_ocr,
                                            ocr_conf=ocr_confidence
                                        )
                                    else:
                                        insert_exit(
                                            None,
                                            ts_iso,
                                            failed_full_path,
                                            failed_crop_path,
                                            status="OCR_FAILED",
                                            vehicle_conf=vehicle_conf,
                                            plate_conf=plate_conf,
                                            vehicle_crop_path=failed_vehicle_crop_path,
                                            ocr_raw_output=raw_ocr,
                                            ocr_conf=ocr_confidence
                                        )
                                    #print("/n/n/n/n/n/n/n Info inserted after ",s["plate_attempts"],"attempt /n/n/n/n/n/n")
                                    s["db_written"] = True
                                    s["plate_fail_saved"] = True
                                    s["processing"] = True

                            

                        logging.info(
                            f"[{self.name}] OCR Submit Requested | Track={tid}"
                        )
                        queued = self.ocr_worker.submit(
                            plate_crop,
                            on_ocr_result
                        )
                        print("Debug Queued",queued)

                        if queued:
                            logging.info(
                                f"[{self.name}] OCR Queued Successfully | Track={tid}"
                            )
                            s["ocr_pending"] = True
                            print("Process status updated ")
                        else:
                            logging.error(
                                f"[{self.name}] NOT RECORDED IN DB | "
                                f"Reason=OCR Queue Full | Track={tid}"
                            )

                    # ======================================
                    # PLATE NOT DETECTED
                    # ======================================
                    # ======================================
                    # PLATE NOT DETECTED / LOW CONFIDENCE
                    # ======================================
                    else:
                        print("Debug::::::  Statu",s)
                        print("Debug::::::  Plate Attempts",s["plate_attempts"], "and max plate attempts", self.cfg.plate_fail_max_attempts )

                        if (
                            s["plate_attempts"] >= self.cfg.plate_fail_max_attempts
                            and not s["plate_fail_saved"]
                        ):
                            print("\n\n\n\n\n","Entered attempts greater that config \n\n\n\n\n\n")
                            s["processing"] = True

                            ts_iso = self.timestamp().isoformat()
                            ts_str = self.timestamp().strftime("%Y%m%d_%H%M%S")

                            base_dir = "data/snapshots"

                            # ==================================================
                            # LOW CONFIDENCE PLATE
                            # ==================================================

                            if plate_detected:

                                fail_dir = f"{self.name.lower()}_low_confidence"

                                snapshot_dir = os.path.join(
                                    base_dir,
                                    fail_dir
                                )

                                os.makedirs(
                                    snapshot_dir,
                                    exist_ok=True
                                )

                                full_path = os.path.join(
                                    snapshot_dir,
                                    f"{self.name}_{tid}_{ts_str}_full.jpg"
                                )

                                vehicle_crop_path = os.path.join(
                                    snapshot_dir,
                                    f"{self.name}_{tid}_{ts_str}_vehicle.jpg"
                                )

                                if self.cfg.save_plate_fail_snapshots:

                                    cv2.imwrite(
                                        full_path,
                                        frame
                                    )

                                    cv2.imwrite(
                                        vehicle_crop_path,
                                        crop
                                    )

                                logging.warning(
                                    f"[{self.name}] PLATE LOW CONFIDENCE | "
                                    f"Confidence={plate_conf:.3f} | "
                                    f"VehicleConf={conf:.3f}"
                                )
                                if self.camera_type == "ENTRY":

                                    insert_entry(
                                        None,
                                        ts_iso,
                                        full_path,
                                        None,
                                        status="PLATE_LOW_CONFIDENCE_ENTRY",
                                        vehicle_conf=conf,
                                        plate_conf=plate_conf,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=None
                                    )

                                else:

                                    insert_exit(
                                        None,
                                        ts_iso,
                                        full_path,
                                        None,
                                        status="PLATE_LOW_CONFIDENCE_EXIT",
                                        vehicle_conf=conf,
                                        plate_conf=plate_conf,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=None
                                    )


                            # ==================================================
                            # NO PLATE DETECTED
                            # ==================================================

                            else:

                                fail_dir = f"{self.name.lower()}_failed"

                                snapshot_dir = os.path.join(
                                    base_dir,
                                    fail_dir
                                )

                                os.makedirs(
                                    snapshot_dir,
                                    exist_ok=True
                                )

                                full_path = os.path.join(
                                    snapshot_dir,
                                    f"{self.name}_{tid}_{ts_str}_full.jpg"
                                )

                                vehicle_crop_path = os.path.join(
                                    snapshot_dir,
                                    f"{self.name}_{tid}_{ts_str}_vehicle.jpg"
                                )

                                if self.cfg.save_plate_fail_snapshots:

                                    cv2.imwrite(
                                        full_path,
                                        frame
                                    )

                                    cv2.imwrite(
                                        vehicle_crop_path,
                                        crop
                                    )

                                logging.warning(
                                    f"[{self.name}] PLATE NOT DETECTED | "
                                    f"VehicleConf={conf:.3f}"
                                )
                                if self.camera_type == "ENTRY":

                                    insert_entry(
                                        None,
                                        ts_iso,
                                        full_path,
                                        None,
                                        status="PLATE_NOT_DETECTED_ENTRY",
                                        vehicle_conf=conf,
                                        plate_conf=None,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=None
                                    )

                                else:

                                    insert_exit(
                                        None,
                                        ts_iso,
                                        full_path,
                                        None,
                                        status="PLATE_NOT_DETECTED_EXIT",
                                        vehicle_conf=conf,
                                        plate_conf=None,
                                        vehicle_crop_path=vehicle_crop_path,
                                        ocr_raw_output=None
                                    )

                                # DB insertion will be updated in Phase 4

                            s["plate_fail_saved"] = True
                            s["db_written"] = True

                # ======================================
                # DRAW BOXES (DEV MODE)
                # ======================================
                if not self.cfg.headless and self.cfg.show_boxes:

                    label = f"ID:{tid} | {conf:.2f}"
                    if s["crossed"]:
                        label += f" | {self.camera_type} COUNTED"
                    if s["plate"]:
                        label += f" | {s['plate']}"
                    elif s["plate_fail_saved"]:
                        label += " | PLATE UNREAD"

                    color = (0, 255, 0) if s.get("plate") else (0, 255, 255)

                    # Draw vehicle box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Highlight the point used by the line-crossing check.
                    radius = max(8, frame.shape[0] // 90)
                    cv2.circle(frame, midpoint, radius + 3, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(frame, midpoint, radius, (255, 255, 0), -1, cv2.LINE_AA)

                    # Draw label
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

        if not self.cfg.headless:
            cv2.line(frame, self.line.p1, self.line.p2, (0, 0, 255), 2)

        self.cleanup_tracks()
        # # ======================================
        # # SAVE OUTPUT VIDEO
        # # ======================================
        # if self.video_writer:

        #     frame_out = cv2.resize(frame, self.cfg.output_resolution)
        #     self.video_writer.write(frame_out)

        return frame


    def release(self):

        logging.info(
            f"[{self.name}] Stopping RTSP capture..."
        )

        self.capture_running = False

        if self.capture_thread is not None:

            self.capture_thread.join(
                timeout=3.0
            )

        if self.cap is not None:

            try:
                self.cap.release()
            except Exception:
                pass

            self.cap = None

        logging.info(
            f"[{self.name}] RTSP capture stopped"
        )

