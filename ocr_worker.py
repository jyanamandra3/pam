import threading
import queue
import logging
import cv2
import torch
import torch.nn as nn

from google.cloud import vision
from plate_grammar import extract_indian_plate

OCR_SUCCESS = "SUCCESS"
OCR_FAILED = "OCR_FAILED"
NETWORK_ERROR = "NETWORK_ERROR"

class CRNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.ReLU(),

            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(),

            nn.MaxPool2d((2, 1)),

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(512),

            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(512),

            nn.MaxPool2d((2, 1))
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):

        feat = self.cnn(x)

        feat = feat.mean(2)

        feat = feat.permute(0, 2, 1)

        rnn_out, _ = self.rnn(feat)

        return self.fc(rnn_out)

class OCRWorker:

    # def __init__(self, cred_path, max_queue=300):

    #     self.q = queue.Queue(maxsize=max_queue)

    #     self.client = vision.ImageAnnotatorClient.from_service_account_file(cred_path)

    #     self.thread = threading.Thread(target=self._run, daemon=True)
    #     self.thread.start()



    def __init__(
        self,
        cred_path,
        ocr_engine="google",
        crnn_model_path=None,
        crnn_charset_path=None,
        crnn_img_height=48,
        crnn_img_width=160,
        max_queue=300):

        self.q = queue.Queue(maxsize=max_queue)

        self.ocr_engine = ocr_engine.lower()

        self.crnn_img_height = crnn_img_height
        self.crnn_img_width = crnn_img_width

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ---------------------------------
        # Google Vision
        # ---------------------------------

        self.client = None

        if self.ocr_engine == "google":

            self.client = (
                vision.ImageAnnotatorClient
                .from_service_account_file(cred_path)
            )

        # ---------------------------------
        # CRNN
        # ---------------------------------

        self.crnn_model = None
        self.crnn_charset = None

        if self.ocr_engine == "crnn":

            self._load_crnn(
                crnn_model_path,
                crnn_charset_path
            )

        # ---------------------------------
        # Worker Thread
        # ---------------------------------

        self.thread = threading.Thread(
            target=self._run,
            daemon=True
        )

        self.thread.start()


    # ---------------------------------
    
    def _load_crnn(self, model_path, charset_path):

        logging.info("Loading CRNN OCR model...")
        logging.info(f"CRNN Model   : {model_path}")
        logging.info(f"CRNN Charset : {charset_path}")
        logging.info(f"CRNN Device  : {self.device}")

        # ---------------------------------
        # Load charset
        # ---------------------------------

        with open(charset_path, "r", encoding="utf-8") as f:
            self.crnn_charset = f.read().strip()

        # ---------------------------------
        # Build model
        # ---------------------------------

        self.crnn_model = CRNN(
            len(self.crnn_charset) + 1
        )

        # ---------------------------------
        # Load weights
        # ---------------------------------

        state_dict = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        self.crnn_model.load_state_dict(state_dict)

        self.crnn_model.to(self.device)

        self.crnn_model.eval()

        logging.info(
            f"CRNN loaded successfully "
            f"({len(self.crnn_charset)} characters)"
        )       

    # ---------------------------------

    def _preprocess_crnn(self, img):

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            (
                self.crnn_img_width,
                self.crnn_img_height
            )
        )

        gray = gray.astype("float32") / 255.0

        tensor = torch.from_numpy(gray)

        tensor = tensor.unsqueeze(0)
        tensor = tensor.unsqueeze(0)

        return tensor

    # ---------------------------------

    def _infer_crnn(self, image):

        tensor = self._preprocess_crnn(image)

        tensor = tensor.to(self.device)

        with torch.no_grad():

            logits = self.crnn_model(tensor)

            probs = torch.softmax(
                logits,
                dim=2
            )

            indices = torch.argmax(
                probs,
                dim=2
            )[0]

        text = []
        confidences = []

        previous = 0

        for t, idx in enumerate(indices.tolist()):

            # CTC blank
            if idx == 0:
                previous = idx
                continue

            # Repeated character
            if idx == previous:
                continue

            char_index = idx - 1

            if (
                0 <= char_index <
                len(self.crnn_charset)
            ):

                text.append(
                    self.crnn_charset[char_index]
                )

                confidences.append(
                    probs[0, t, idx].item()
                )

            previous = idx

        plate_text = "".join(text)

        if confidences:

            confidence = sum(confidences) / len(confidences)

        else:

            confidence = 0.0

        return (
            plate_text,
            round(confidence, 4)
        )


    # ---------------------------------

    def submit(self, crop, callback):
        """
        crop: image

        callback(status, plate_text, raw_ocr,ocr_confidence)

        status:
            OCR_SUCCESS
            OCR_FAILED
            NETWORK_ERROR

        plate_text:
            Parsed Indian plate or None

        raw_ocr:
            Raw Google Vision OCR output or None
        """

        if self.q.full():
            logging.error(
                f"OCR Queue Full ({self.q.qsize()}/{self.q.maxsize})"
            )
            return False

        self.q.put((crop.copy(), callback))

        logging.info(
            f"OCR Job Queued ({self.q.qsize()}/{self.q.maxsize})"
        )

        return True
    # ---------------------------------

    def _run(self):

        while True:
            crop, callback = self.q.get()

            try:

                # ==================================================
                # GOOGLE VISION
                # ==================================================

                if self.ocr_engine == "google":

                    _, enc = cv2.imencode(
                        ".jpg",
                        crop
                    )

                    res = self.client.text_detection(
                        image=vision.Image(
                            content=enc.tobytes()
                        )
                    )

                    # -------------------------------
                    # Raw OCR
                    # -------------------------------

                    raw = (
                        res.text_annotations[0].description
                        if res.text_annotations
                        else None
                    )

                    ocr_confidence = None

                    # -------------------------------
                    # Plate Parsing
                    # -------------------------------

                    plate = (
                        extract_indian_plate(raw)
                        if raw
                        else None
                    )

                    status = (
                        OCR_SUCCESS
                        if plate
                        else OCR_FAILED
                    )

                    print("\n" + "=" * 70)
                    print("OCR WORKER")
                    print("=" * 70)
                    print("ENGINE       : GOOGLE")
                    print(f"RAW OCR      : {repr(raw)}")
                    print(f"PARSED PLATE : {repr(plate)}")

                    logging.info("=" * 70)
                    logging.info("OCR WORKER")
                    logging.info("ENGINE       : GOOGLE")
                    logging.info(f"RAW OCR      : {repr(raw)}")
                    logging.info(f"PARSED PLATE : {repr(plate)}")

                    # -------------------------------
                    # Google Vision API Errors
                    # -------------------------------

                    if res.error.message:

                        print(
                            f"VISION ERROR : {res.error.message}"
                        )

                        logging.error(
                            f"VISION ERROR : {res.error.message}"
                        )

                # ==================================================
                # CRNN
                # ==================================================

                elif self.ocr_engine == "crnn":

                    raw, ocr_confidence = self._infer_crnn(
                        crop
                    )

                    # --------------------------------
                    # IMPORTANT:
                    # CRNN raw output also goes through
                    # Indian plate grammar/parser.
                    # --------------------------------

                    plate = (
                        extract_indian_plate(raw)
                        if raw
                        else None
                    )

                    status = (
                        OCR_SUCCESS
                        if plate
                        else OCR_FAILED
                    )

                    print("\n" + "=" * 70)
                    print("OCR WORKER")
                    print("=" * 70)
                    print("ENGINE       : CRNN")
                    print(f"RAW OCR      : {repr(raw)}")
                    print(f"PARSED PLATE : {repr(plate)}")
                    print(
                        f"OCR CONF     : {ocr_confidence}"
                    )

                    logging.info("=" * 70)
                    logging.info("OCR WORKER")
                    logging.info("ENGINE       : CRNN")
                    logging.info(f"RAW OCR      : {repr(raw)}")
                    logging.info(f"PARSED PLATE : {repr(plate)}")
                    logging.info(
                        f"OCR CONF     : {ocr_confidence}"
                    )

                else:

                    raise ValueError(
                        f"Unsupported OCR engine: "
                        f"{self.ocr_engine}"
                    )

                # ==================================================
                # CALLBACK
                # ==================================================

                print(
                    f"CALLBACK     : {repr(plate)}"
                )

                logging.info(
                    f"STATUS       : {status}"
                )

                logging.info(
                    f"CALLBACK     : {repr(plate)}"
                )

                logging.info(
                    f"RAW OCR      : {repr(raw)}"
                )

                logging.info(
                    f"OCR CONF     : {ocr_confidence}"
                )

                callback(
                    status,
                    plate,
                    raw,
                    ocr_confidence
                )

            except Exception as e:
                print(f"OCR EXCEPTION: {e}")
                logging.exception("OCR exception")
                callback(NETWORK_ERROR,None,None,None)

            finally:
                self.q.task_done()