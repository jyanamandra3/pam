import os
import re
import time
import shutil
import threading
import logging

from datetime import datetime, timezone, timedelta

import cv2
from google.cloud import vision

from plate_grammar import extract_indian_plate
from database import (
    insert_entry,
    insert_exit,
    close_session,
    increment_recognized
)



class PendingOCRWorker:

    def __init__(self, cfg):

        self.cfg = cfg
        self.running = True

        # --------------------------------------------------
        # IST timezone
        # --------------------------------------------------

        self.IST = timezone(
            timedelta(hours=5, minutes=30)
        )

        # --------------------------------------------------
        # Google Vision
        # --------------------------------------------------

        self.client = vision.ImageAnnotatorClient.from_service_account_file(
            cfg.google_cred
        )

        # --------------------------------------------------
        # Folders
        # --------------------------------------------------

        self.pending_folder = cfg.pending_ocr_folder
        self.processed_folder = cfg.pending_processed_folder

        os.makedirs(
            self.pending_folder,
            exist_ok=True
        )

        os.makedirs(
            self.processed_folder,
            exist_ok=True
        )

        # --------------------------------------------------
        # Retry interval
        # --------------------------------------------------

        self.interval_seconds = (
            cfg.pending_ocr_retry_interval * 60
        )

        # --------------------------------------------------
        # Background thread
        # --------------------------------------------------

        self.thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="PendingOCRWorker"
        )

        self.thread.start()

        logging.info(
            "Pending OCR Worker started | "
            f"Interval={cfg.pending_ocr_retry_interval} minutes"
        )


    # ======================================================
    # RUN LOOP
    # ======================================================

    def _run(self):

        while self.running:

            try:

                self.process_pending_files()

            except Exception:

                logging.exception(
                    "Unexpected error in Pending OCR Worker"
                )

            # --------------------------------------------------
            # Wait until next scheduled run
            # --------------------------------------------------

            time.sleep(
                self.interval_seconds
            )


    # ======================================================
    # PROCESS PENDING FILES
    # ======================================================

    def process_pending_files(self):

        if not self.cfg.pending_ocr_enabled:
            return

        try:

            files = [
                f for f in os.listdir(self.pending_folder)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                )
            ]

        except Exception:

            logging.exception(
                "Unable to read Pending OCR folder"
            )

            return

        if not files:

            logging.info(
                "Pending OCR check | No pending files"
            )

            return

        logging.info(
            f"Pending OCR check | "
            f"{len(files)} file(s) found"
        )

        # --------------------------------------------------
        # Process files one by one
        # --------------------------------------------------

        for filename in sorted(files):

            pending_path = os.path.join(
                self.pending_folder,
                filename
            )

            success = self.process_file(
                filename,
                pending_path
            )

            # --------------------------------------------------
            # IMPORTANT:
            #
            # If Google Vision is unavailable, stop this cycle.
            # Leave the remaining files untouched.
            # --------------------------------------------------

            if success == "NETWORK_ERROR":

                logging.warning(
                    "Google Vision still unavailable. "
                    "Stopping Pending OCR cycle."
                )

                break


    # ======================================================
    # PROCESS ONE FILE
    # ======================================================

    def process_file(
        self,
        filename,
        pending_path
    ):

        logging.info(
            f"Pending OCR processing -> {filename}"
        )

        # --------------------------------------------------
        # Parse metadata from filename
        #
        # ENTRY_17_20260811_120530_crop.jpg
        #
        # ENTRY
        # 17
        # 20260811
        # 120530
        # crop.jpg
        # --------------------------------------------------

        metadata = self.parse_filename(
            filename
        )

        if metadata is None:

            logging.error(
                f"Invalid Pending OCR filename -> {filename}"
            )

            return "INVALID"


        camera = metadata["camera"]
        camera_type = metadata["camera_type"]
        track_id = metadata["track_id"]
        timestamp = metadata["timestamp"]
        vehicle_conf = metadata["vehicle_conf"]
        plate_conf = metadata["plate_conf"]

        # --------------------------------------------------
        # Derive original snapshot paths
        # --------------------------------------------------

        project_root = os.path.dirname(
            os.path.abspath(__file__)
        )

        camera_folder = camera.lower()

        snapshots_folder = os.path.join(
            project_root,
            "data",
            "snapshots",
            camera_folder
        )

        # --------------------------------------------------
        # Original vehicle crop path
        # --------------------------------------------------

        vehicle_filename = (
            f"{camera}_{track_id}_{timestamp}_vehicle.jpg"
        )

        vehicle_crop_path = os.path.join(
            snapshots_folder,
            vehicle_filename
        )

        if os.path.exists(vehicle_crop_path):

            logging.info(
                f"[Pending OCR] Vehicle crop found -> "
                f"{vehicle_crop_path}"
            )

        else:

            logging.warning(
                f"[Pending OCR] Vehicle crop NOT found -> "
                f"{vehicle_crop_path}"
            )

            vehicle_crop_path = None

        # Original crop filename
        original_crop_path = os.path.join(
            snapshots_folder,
            filename
        )

        # ENTRY_17_20260811_120530_crop.jpg
        #
        # ->
        #
        # ENTRY_17_20260811_120530_full.jpg

        full_filename = f"{camera}_{track_id}_{timestamp}_full.jpg"

        full_path = os.path.join(
            snapshots_folder,
            full_filename
        )

        # --------------------------------------------------
        # Read pending crop
        # --------------------------------------------------

        crop = cv2.imread(
            pending_path
        )

        if crop is None:

            logging.error(
                f"Unable to read Pending OCR image -> "
                f"{pending_path}"
            )

            return "INVALID"


        # ==================================================
        # GOOGLE VISION
        # ==================================================

        try:

            success, encoded = cv2.imencode(
                ".jpg",
                crop
            )

            if not success:

                logging.error(
                    f"Unable to encode Pending OCR image -> "
                    f"{filename}"
                )

                return "INVALID"


            response = self.client.text_detection(
                image=vision.Image(
                    content=encoded.tobytes()
                )
            )

            # --------------------------------------------------
            # Google Vision API error
            # --------------------------------------------------

            if response.error.message:

                logging.error(
                    f"[Pending OCR] Google Vision error | "
                    f"{response.error.message}"
                )

                return "NETWORK_ERROR"


            # --------------------------------------------------
            # Raw OCR
            # --------------------------------------------------

            raw = (
                response.text_annotations[0].description
                if response.text_annotations
                else None
            )

            logging.info(
                f"[Pending OCR] RAW | "
                f"{filename} | {repr(raw)}"
            )


            # --------------------------------------------------
            # Plate extraction
            # --------------------------------------------------

            plate = (
                extract_indian_plate(raw)
                if raw
                else None
            )

            # ==================================================
            # OCR FAILED
            # ==================================================

            if not plate:

                logging.warning(
                    f"[Pending OCR] OCR FAILED | "
                    f"Camera={camera} | "
                    f"Track={track_id} | "
                    f"File={filename}"
                )

                self.write_ocr_failed_record(
                    camera_type=camera_type,
                    timestamp=timestamp,
                    full_path=full_path,
                    pending_path=pending_path,
                    ocr_raw_output=raw,
                    vehicle_conf=vehicle_conf,
                    plate_conf=plate_conf,
                    vehicle_crop_path=vehicle_crop_path
                )

                self.move_to_processed(
                    pending_path,
                    filename
                )

                return "OCR_FAILED"


            # ==================================================
            # OCR SUCCESS
            # ==================================================

            logging.info(
                f"[Pending OCR] OCR SUCCESS | "
                f"Camera={camera} | "
                f"Track={track_id} | "
                f"Plate={plate}"
            )
            increment_recognized(camera, camera_type)
            self.write_success_record(
                camera_type=camera_type,
                plate=plate,
                timestamp=timestamp,
                full_path=full_path,
                pending_path=pending_path,
                raw_ocr=raw,
                vehicle_conf=vehicle_conf,
                plate_conf=plate_conf,
                vehicle_crop_path=vehicle_crop_path,
                ocr_conf=None
            )

            # --------------------------------------------------
            # Move pending image to processed
            # --------------------------------------------------

            self.move_to_processed(
                pending_path,
                filename
            )

            return "SUCCESS"


        # ==================================================
        # NETWORK / API EXCEPTION
        # ==================================================

        except Exception as e:

            logging.exception(
                f"[Pending OCR] Google Vision exception | "
                f"File={filename}"
            )

            # IMPORTANT:
            #
            # Do NOT move the image.
            # Do NOT update the database.
            #
            # It stays in pending_ocr and will be retried
            # during the next scheduled cycle.

            return "NETWORK_ERROR"


    # ======================================================
    # PARSE FILENAME
    # ======================================================

    # def parse_filename(
    #     self,
    #     filename
    # ):

    #     try:

    #         name = os.path.splitext(
    #             filename
    #         )[0]

    #         parts = name.split("_")

    #         # Expected:
    #         #
    #         # ENTRY_17_20260811_120530_crop

    #         if len(parts) < 5:

    #             return None

    #         camera = parts[0]

    #         track_id = parts[1]

    #         date_part = parts[2]

    #         time_part = parts[3]

    #         if camera not in ("ENTRY", "EXIT"):

    #             logging.error(
    #                 f"Invalid camera in filename: {filename}"
    #             )

    #             return None

    #         timestamp_naive = datetime.strptime(
    #             f"{date_part} {time_part}",
    #             "%Y%m%d %H%M%S"
    #         )

    #         timestamp = timestamp_naive.replace(
    #             tzinfo=self.IST
    #         )

    #         return {
    #             "camera": camera,
    #             "track_id": int(track_id),
    #             "timestamp": timestamp.isoformat()
    #         }

    #     except Exception:

    #         logging.exception(
    #             f"Unable to parse Pending OCR filename: "
    #             f"{filename}"
    #         )

    #         return None


    def parse_filename(self, filename):

        match = re.fullmatch(
            r"(?P<camera>[A-Za-z0-9][A-Za-z0-9_-]*)_(?P<track_id>\d+)_"
            r"(?P<timestamp>\d{8}_\d{6})"
            r"(?:_VC(?P<vehicle_conf>\d+(?:\.\d+)?))?"
            r"(?:_PC(?P<plate_conf>\d+(?:\.\d+)?))?"
            r"(?:_(?P<camera_type>ENTRY|EXIT))?_crop",
            os.path.splitext(filename)[0]
        )
        if match is None:
            return None

        metadata = match.groupdict()
        if metadata["camera_type"] is None:
            # Filenames created before named cameras used the role as the name.
            camera = metadata["camera"]
            if camera not in ("ENTRY", "EXIT"):
                return None
            metadata["camera_type"] = camera

        metadata["track_id"] = int(metadata["track_id"])
        for key in ("vehicle_conf", "plate_conf"):
            if metadata[key] is not None:
                metadata[key] = float(metadata[key])
        return metadata

    def find_vehicle_crop(self, metadata):

        camera = metadata["camera"]
        track_id = metadata["track_id"]
        timestamp = metadata["timestamp"]

        vehicle_filename = (
            f"{camera}_{track_id}_{timestamp}_vehicle.jpg"
        )

        # Vehicle crops are stored in the same camera snapshot folder
        vehicle_path = os.path.join(
            "data",
            "snapshots",
            camera.lower(),
            vehicle_filename
        )

        if os.path.exists(vehicle_path):

            logging.info(
                f"[PENDING OCR] Vehicle crop found -> {vehicle_path}"
            )

            return vehicle_path

        logging.warning(
            f"[PENDING OCR] Vehicle crop NOT found -> {vehicle_path}"
        )

        return None


    # ======================================================
    # SUCCESS → DATABASE
    # ======================================================

    def write_success_record(
        self,
        camera_type,
        plate,
        timestamp,
        full_path,
        pending_path,
        raw_ocr,
        vehicle_conf,
        plate_conf,
        vehicle_crop_path,
        ocr_conf=None
    ):

        # --------------------------------------------------
        # Database should point to processed crop
        # --------------------------------------------------

        processed_path = os.path.join(
            self.processed_folder,
            os.path.basename(pending_path)
        )

        if camera_type == "ENTRY":

            insert_entry(
                plate,
                timestamp,
                full_path,
                processed_path,
                status="IN",
                vehicle_conf=vehicle_conf,
                plate_conf=plate_conf,
                vehicle_crop_path=vehicle_crop_path,
                ocr_raw_output=raw_ocr
            )

        else:

            close_session(
                plate,
                timestamp,
                full_path,
                processed_path,
                vehicle_conf=vehicle_conf,
                plate_conf=plate_conf,
                ocr_conf=None,
                vehicle_crop_path=vehicle_crop_path,
                ocr_raw_output=raw_ocr
            )


    # ======================================================
    # OCR FAILED → DATABASE
    # ======================================================

    def write_ocr_failed_record(
        self,
        camera_type,
        timestamp,
        full_path,
        pending_path,
        ocr_raw_output,
        vehicle_conf,
        plate_conf,
        vehicle_crop_path
    ):

        processed_path = os.path.join(
            self.processed_folder,
            os.path.basename(pending_path)
        )

        if camera_type == "ENTRY":

            insert_entry(
                None,
                timestamp,
                full_path,
                processed_path,
                status="OCR_FAILED",
                vehicle_conf=vehicle_conf,
                plate_conf=plate_conf,
                ocr_conf=None,
                vehicle_crop_path=vehicle_crop_path,
                ocr_raw_output=ocr_raw_output
            )

        else:

            insert_exit(
                None,
                timestamp,
                full_path,
                processed_path,
                status="OCR_FAILED",
                vehicle_conf=vehicle_conf,
                plate_conf=plate_conf,
                ocr_conf=None,
                vehicle_crop_path=vehicle_crop_path,
                ocr_raw_output=ocr_raw_output
            )


    # ======================================================
    # MOVE TO PROCESSED
    # ======================================================

    def move_to_processed(
        self,
        pending_path,
        filename
    ):

        processed_path = os.path.join(
            self.processed_folder,
            filename
        )

        try:

            shutil.move(
                pending_path,
                processed_path
            )

            logging.info(
                f"[Pending OCR] Moved to processed -> "
                f"{filename}"
            )

        except Exception:

            logging.exception(
                f"[Pending OCR] Failed to move "
                f"{filename} to processed folder"
            )


    # ======================================================
    # STOP
    # ======================================================

    def stop(self):

        self.running = False

        logging.info(
            "Pending OCR Worker stopping"
        )