import json
import re
from urllib.parse import urlsplit
from pathlib import Path
from datetime import datetime, timedelta, timezone


class Config:

    def __init__(self, path="config.json"):
        base = Path(__file__).parent

        with open(base / path) as f:
            self.cfg = json.load(f)

        self.base = base
        self._parse()

    def _p(self, p):
        return str(self.base / p)

    def _parse(self):
        c = self.cfg

        # -------------------------
        # Sources
        # -------------------------
        inputs = c["input"]
        self.input_type = inputs["type"]
        if self.input_type not in ("video", "rtsp"):
            raise ValueError("input.type must be video or rtsp")

        if "cameras" in inputs:
            cameras = inputs["cameras"]
        else:
            prefix = "rtsp_" if self.input_type == "rtsp" else ""
            cameras = []
            for role in ("entry", "exit"):
                source = inputs[prefix + role]
                cameras.append(dict(name=role.upper(), type=role.upper(),
                                    source=source, line=role))
                setattr(self, f"{role}_source",
                        self._p(source) if self.input_type == "video" else source)

        if not isinstance(cameras, list):
            raise ValueError("input.cameras must be a list")

        self.cameras = []
        names = set()
        for camera in cameras:
            if not isinstance(camera, dict):
                raise ValueError("Each camera must be an object")
            name = camera.get("name")
            role = camera.get("type")
            source = camera.get("source")
            line = camera.get("line")

            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
                raise ValueError(f"Invalid camera name: {name!r}")
            if name.upper() in names:
                raise ValueError(f"Duplicate camera name: {name}")
            if role not in ("ENTRY", "EXIT"):
                raise ValueError(f"{name}: camera type must be ENTRY or EXIT")
            if name.upper() in ("ENTRY", "EXIT") and name != role:
                raise ValueError(f"{name}: use the legacy camera name only for its matching type")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"{name}: camera source is required")
            if not isinstance(line, str) or not line.strip():
                raise ValueError(f"{name}: calibration line key is required")

            if self.input_type == "video":
                source = self._p(source)
            else:
                url = urlsplit(source)
                if url.scheme not in ("rtsp", "rtsps") or not url.hostname:
                    raise ValueError(f"{name}: source must be an RTSP URL")

            names.add(name.upper())
            self.cameras.append(dict(name=name, type=role, source=source, line=line))

        parking = c.get("parking", {})
        self._parse_basements(parking)
        self._parse_ramps(parking)

        # -------------------------
        # Time
        # -------------------------
        self.IST = timezone(timedelta(hours=5, minutes=30))
        self.time_mode = c["time"]["mode"]

        start = datetime.strptime(
            c["time"]["video_start"],
            "%Y-%m-%d %H:%M:%S"
        )
        self.video_start_ist = start.replace(tzinfo=self.IST)

        # -------------------------
        # Model + assets
        # -------------------------
        m = c["models"]
        self.vehicle_model = self._p(m["vehicle"])
        self.plate_model = self._p(m["plate"])
        self.google_cred = self._p(m["vision_credentials"])
        self.line_config = self._p(m["line_config"])


        # -------------------------
        # OCR
        # -------------------------

        o = c["ocr"]

        self.ocr_engine = o.get("engine", "google").lower()
        if self.ocr_engine not in ("google", "crnn"):
            raise ValueError(
                f"Invalid OCR engine: {self.ocr_engine}. "
                f"Expected 'google' or 'crnn'."
            )

        self.crnn_model = self._p(
            o.get("crnn_model", "weights/crnn.pth")
        )

        self.crnn_charset = self._p(
            o.get("crnn_charset", "weights/charset.txt")
        )

        self.crnn_img_height = o.get(
            "crnn_img_height",
            48
        )

        self.crnn_img_width = o.get(
            "crnn_img_width",
            160
        )

        # -------------------------
        # Runtime
        # -------------------------
   
        r = c["runtime"]

        # NEW ---------------------
        self.mode = r.get("mode", "prod")   # default safe
        self.is_dev = self.mode == "dev"

        # dev/prod behavior
        self.headless = r.get("headless", False) or not self.is_dev

        # independent toggles
        self.save_snapshots = r.get("save_snapshots", False) 
        self.verbose_logs = r.get("verbose_logs", False) 
        self.cpu_threads = r.get("cpu_threads")
        if self.cpu_threads is not None and (
            type(self.cpu_threads) is not int or self.cpu_threads < 1
        ):
            raise ValueError("runtime.cpu_threads must be a positive integer")
        # -------------------------

        self.conf = r["conf_thres"]
        self.plate_conf_thres = r["plate_conf_thres"]
        self.vehicle_crop_padding = r["vehicle_crop_padding"]
        self.class_id = r["car_class_id"]
        self.max_ocr = r["max_ocr_attempts"]
        self.cleanup_frames = r["track_cleanup_frames"]
        self.show_boxes = r.get("show_boxes", True)
        self.plate_fail_max_attempts = r.get("plate_fail_max_attempts", 8)
        self.save_plate_fail_snapshots = r.get("save_plate_fail_snapshots", True)

        self.save_output_video = r.get("save_output_video", False)
        self.output_fps = r.get("output_fps", 20)
        self.output_resolution = tuple(r.get("output_resolution", [1280, 720]))
        self.output_dir = r.get("output_dir", "data/output")

        # -------------------------
        # Pending OCR
        # -------------------------

        p = c["pending_ocr"]

        self.pending_ocr_enabled = p.get("enabled", True)

        self.pending_ocr_retry_interval = (p.get("retry_interval_minutes", 5))

        self.pending_ocr_folder = self._p(p.get("pending_folder", "data/pending_ocr"))

        self.pending_processed_folder = self._p(p.get("processed_folder", "data/processed_ocr"))

        Path(self.pending_ocr_folder).mkdir(parents=True,exist_ok=True)

        Path(self.pending_processed_folder).mkdir(parents=True,exist_ok=True)

        #Stream health
        self.stream_failure_log_interval = r.get("stream_failure_log_interval",30)




    def _parse_basements(self, parking):
        if not isinstance(parking, dict):
            raise ValueError("parking must be an object")
        basements = parking.get("basements", [])
        if not isinstance(basements, list):
            raise ValueError("parking.basements must be a list")

        self.parking_basements = []
        ramp_enabled = parking.get("ramp_enabled", False)
        if type(ramp_enabled) is not bool:
            raise ValueError("parking.ramp_enabled must be true or false")
        names = set()
        assigned_cameras = set()
        for basement in basements:
            if not isinstance(basement, dict):
                raise ValueError("Each parking basement must be an object")
            name = basement.get("name")
            capacity = basement.get("capacity")
            opening_occupied = basement.get("opening_occupied", 0)
            cameras = basement.get("cameras")
            if not isinstance(name, str) or not name.strip() or name.casefold() in names:
                raise ValueError("Each parking basement needs a unique name")
            if type(capacity) is not int or capacity < 1:
                raise ValueError(f"{name}: capacity must be a positive integer")
            if type(opening_occupied) is not int or not 0 <= opening_occupied <= capacity:
                raise ValueError(f"{name}: opening_occupied must be between zero and capacity")
            if ramp_enabled or (cameras is None and len(basements) == 1):
                camera_names = None
            else:
                if not isinstance(cameras, list) or not cameras or any(
                    not isinstance(camera, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", camera)
                    for camera in cameras
                ):
                    raise ValueError(f"{name}: cameras must list the names assigned to this basement")
                camera_names = {camera.upper() for camera in cameras}
                if len(camera_names) != len(cameras) or assigned_cameras & camera_names:
                    raise ValueError(f"{name}: each camera can be assigned to one basement only")
                assigned_cameras.update(camera_names)

            names.add(name.casefold())
            self.parking_basements.append(dict(
                name=name, capacity=capacity, opening_occupied=opening_occupied, cameras=camera_names
            ))

    def _parse_ramps(self, parking):
        self.parking_ramps = []
        self.ramp_only_cameras = set()
        if not parking.get("ramp_enabled", False):
            return

        ramps = parking.get("ramps")
        if not isinstance(ramps, list) or not ramps:
            raise ValueError("parking.ramps must contain at least one ramp when enabled")

        basements = {basement["name"] for basement in self.parking_basements}
        roles = {camera["name"].upper(): camera["type"] for camera in self.cameras}
        names = set()
        assigned = set()
        entrance_cameras = set()

        for ramp in ramps:
            if not isinstance(ramp, dict):
                raise ValueError("Each parking ramp must be an object")
            name = ramp.get("name")
            source = ramp.get("from")
            destination = ramp.get("to")
            if not isinstance(name, str) or not name.strip() or name.casefold() in names:
                raise ValueError("Each parking ramp needs a unique name")
            if "from" not in ramp or (source is not None and (
                not isinstance(source, str) or source not in basements
            )):
                raise ValueError(f"{name}: from must be null (Entrance) or a basement name")
            if not isinstance(destination, str) or destination not in basements or source == destination:
                raise ValueError(f"{name}: to must be a different configured basement")

            parsed = dict(name=name, source=source, destination=destination)
            for key, role in (("entry_cameras", "ENTRY"), ("exit_cameras", "EXIT")):
                cameras = ramp.get(key)
                if not isinstance(cameras, list) or not cameras:
                    raise ValueError(f"{name}: {key} must list at least one camera")
                camera_names = set()
                for camera in cameras:
                    if not isinstance(camera, str) or roles.get(camera.upper()) != role:
                        raise ValueError(f"{name}: {camera!r} must be a configured {role} camera")
                    camera_key = camera.upper()
                    if camera_key in assigned:
                        raise ValueError(f"{name}: {camera} is already assigned to a ramp")
                    camera_names.add(camera_key)
                    assigned.add(camera_key)
                parsed[key] = camera_names
                if source is None:
                    entrance_cameras.update(camera_names)

            names.add(name.casefold())
            self.parking_ramps.append(parsed)

        if not entrance_cameras:
            raise ValueError("At least one ramp must connect the entrance to a basement")

        connected = {None}
        for _ in basements:
            for ramp in self.parking_ramps:
                endpoints = {ramp["source"], ramp["destination"]}
                if endpoints & connected:
                    connected.update(endpoints)
        if not basements <= connected:
            raise ValueError("Every basement must connect to the entrance through a ramp")

        # Use separate gate cameras when present, otherwise count entrance ramps at the site boundary.
        gate_cameras = roles.keys() - assigned
        gate_roles = {roles[camera] for camera in gate_cameras}
        self.ramp_only_cameras = assigned - {
            camera for camera in entrance_cameras if roles[camera] not in gate_roles
        }

    # -------------------------
    # Time helpers
    # -------------------------
    def now_ist(self):
        return datetime.now(self.IST)

    def video_ms_to_ist(self, ms):
        return self.video_start_ist + timedelta(milliseconds=ms)
