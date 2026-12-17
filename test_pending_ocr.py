import time
import logging

from config_loader import Config
from pending_ocr_worker import PendingOCRWorker


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# ============================================================
# TEST
# ============================================================

def main():

    logging.info("=" * 70)
    logging.info("PENDING OCR WORKER TEST")
    logging.info("=" * 70)

    cfg = Config()

    logging.info(
        f"Pending OCR folder   : {cfg.pending_ocr_folder}"
    )

    logging.info(
        f"Processed OCR folder : {cfg.pending_processed_folder}"
    )

    logging.info(
        f"Retry interval       : "
        f"{cfg.pending_ocr_retry_interval} minutes"
    )

    # --------------------------------------------------------
    # Start worker
    # --------------------------------------------------------

    worker = PendingOCRWorker(cfg)

    logging.info(
        "Pending OCR Worker started for test."
    )

    # --------------------------------------------------------
    # Give worker time to process the pending file
    # --------------------------------------------------------

    logging.info(
        "Waiting for Pending OCR processing..."
    )

    time.sleep(30)

    # --------------------------------------------------------
    # Stop worker
    # --------------------------------------------------------

    worker.stop()

    logging.info("=" * 70)
    logging.info("PENDING OCR WORKER TEST FINISHED")
    logging.info("=" * 70)


if __name__ == "__main__":
    main()