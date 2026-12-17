import cv2
import os
import time
import logging
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

RTSP_URL = "rtsp://user:password@ip/stream"

OUTPUT_DIR = "rtsp_test"

TEST_DURATION_SECONDS = 300

# Save the diagnostic video
SAVE_VIDEO = True

# Save frames around failures
SAVE_FAILURE_FRAMES = True

# Number of consecutive failed reads before we consider
# this a significant failure event.
FAILURE_THRESHOLD = 5

# RTSP transport
# "tcp" is generally preferable for diagnostics.
# We pass this to FFmpeg through the environment below.
RTSP_TRANSPORT = "tcp"


# ============================================================
# DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

FAILURE_DIR = os.path.join(
    OUTPUT_DIR,
    "failures"
)

os.makedirs(FAILURE_DIR, exist_ok=True)


# ============================================================
# LOGGING
# ============================================================

log_file = os.path.join(
    OUTPUT_DIR,
    "rtsp_test.log"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logging.info("==============================================")
logging.info("RTSP STREAM DIAGNOSTIC TEST")
logging.info("==============================================")
logging.info(
    f"Test duration: {TEST_DURATION_SECONDS} seconds"
)
logging.info(
    f"RTSP transport: {RTSP_TRANSPORT}"
)


# ============================================================
# FORCE TCP
# ============================================================

os.environ[
    "OPENCV_FFMPEG_CAPTURE_OPTIONS"
] = f"rtsp_transport;{RTSP_TRANSPORT}"


# ============================================================
# OPEN STREAM
# ============================================================

logging.info("Opening RTSP stream...")

cap = cv2.VideoCapture(
    RTSP_URL,
    cv2.CAP_FFMPEG
)

if not cap.isOpened():

    logging.error(
        "Unable to open RTSP stream."
    )

    raise SystemExit(1)


logging.info(
    "RTSP stream opened successfully."
)


# ============================================================
# STREAM INFORMATION
# ============================================================

width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

logging.info(
    f"Stream resolution: {width}x{height}"
)

logging.info(
    f"Reported FPS: {fps}"
)


# ============================================================
# VIDEO WRITER
# ============================================================

video_writer = None

if SAVE_VIDEO:

    output_video = os.path.join(
        OUTPUT_DIR,
        "stream_test.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    # Some RTSP cameras don't report FPS correctly.
    if fps <= 0 or fps > 120:
        fps = 25.0

    video_writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height)
    )

    if not video_writer.isOpened():

        logging.error(
            "Unable to open video writer."
        )

        cap.release()
        raise SystemExit(1)

    logging.info(
        f"Saving diagnostic video -> {output_video}"
    )


# ============================================================
# TEST STATE
# ============================================================

start_time = time.time()

frame_count = 0

successful_reads = 0

failed_reads = 0

consecutive_failures = 0

failure_events = 0

last_good_frame = None

last_good_frame_time = None

failure_active = False

failure_start_time = None


# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        elapsed = time.time() - start_time

        if elapsed >= TEST_DURATION_SECONDS:

            logging.info(
                "Test duration reached."
            )

            break


        # ----------------------------------------------------
        # READ FRAME
        # ----------------------------------------------------

        read_start = time.time()

        ret, frame = cap.read()

        read_duration = (
            time.time() - read_start
        )


        # ====================================================
        # SUCCESS
        # ====================================================

        if ret and frame is not None:

            successful_reads += 1
            frame_count += 1

            consecutive_failures = 0


            # -----------------------------------------------
            # If we were previously in a failure
            # -----------------------------------------------

            if failure_active:

                recovery_time = (
                    time.time() - failure_start_time
                )

                logging.warning(
                    f"RTSP STREAM RECOVERED | "
                    f"Failure duration="
                    f"{recovery_time:.3f}s | "
                    f"Successful frame={frame_count}"
                )


                # -------------------------------------------
                # Save first frame after failure
                # -------------------------------------------

                if SAVE_FAILURE_FRAMES:

                    recovery_filename = (
                        f"failure_"
                        f"{failure_events:04d}"
                        f"_first_after.jpg"
                    )

                    recovery_path = os.path.join(
                        FAILURE_DIR,
                        recovery_filename
                    )

                    cv2.imwrite(
                        recovery_path,
                        frame
                    )

                    logging.info(
                        f"Saved first frame after "
                        f"failure -> {recovery_path}"
                    )


                failure_active = False
                failure_start_time = None


            # -----------------------------------------------
            # Save frame to diagnostic video
            # -----------------------------------------------

            if video_writer:

                video_writer.write(frame)


            # -----------------------------------------------
            # Keep latest successful frame
            # -----------------------------------------------

            last_good_frame = frame.copy()

            last_good_frame_time = time.time()


        # ====================================================
        # FAILURE
        # ====================================================

        else:

            failed_reads += 1

            consecutive_failures += 1


            logging.warning(
                f"RTSP FRAME READ FAILED | "
                f"Failure={failed_reads} | "
                f"Consecutive={consecutive_failures} | "
                f"ReadTime={read_duration:.3f}s"
            )


            # -----------------------------------------------
            # First failure of a failure event
            # -----------------------------------------------

            if not failure_active:

                failure_active = True

                failure_events += 1

                failure_start_time = time.time()


                logging.warning(
                    f"RTSP FAILURE EVENT #{failure_events} STARTED"
                )


                # -------------------------------------------
                # Save last good frame
                # -------------------------------------------

                if (
                    SAVE_FAILURE_FRAMES
                    and last_good_frame is not None
                ):

                    filename = (
                        f"failure_"
                        f"{failure_events:04d}"
                        f"_last_good.jpg"
                    )

                    path = os.path.join(
                        FAILURE_DIR,
                        filename
                    )

                    cv2.imwrite(
                        path,
                        last_good_frame
                    )

                    age = (
                        time.time()
                        - last_good_frame_time
                    )

                    logging.warning(
                        f"Saved last good frame -> "
                        f"{path} | "
                        f"Frame age={age:.3f}s"
                    )


            # -----------------------------------------------
            # Significant failure
            # -----------------------------------------------

            if (
                consecutive_failures
                == FAILURE_THRESHOLD
            ):

                logging.error(
                    f"RTSP FAILURE EVENT "
                    f"#{failure_events} | "
                    f"Reached "
                    f"{FAILURE_THRESHOLD} "
                    f"consecutive failures"
                )


        # ====================================================
        # PERIODIC STATUS
        # ====================================================

        if frame_count > 0 and frame_count % 100 == 0:

            logging.info(
                f"STATUS | "
                f"Frames={frame_count} | "
                f"Successful={successful_reads} | "
                f"Failed={failed_reads} | "
                f"FailureEvents={failure_events} | "
                f"Elapsed={elapsed:.1f}s"
            )


finally:

    logging.info(
        "Stopping RTSP diagnostic test..."
    )

    cap.release()

    if video_writer:

        video_writer.release()


# ============================================================
# FINAL REPORT
# ============================================================

total_reads = (
    successful_reads + failed_reads
)

if total_reads > 0:

    success_rate = (
        successful_reads
        / total_reads
        * 100
    )

else:

    success_rate = 0


logging.info("==============================================")
logging.info("RTSP TEST COMPLETE")
logging.info("==============================================")

logging.info(
    f"Total successful frames : "
    f"{successful_reads}"
)

logging.info(
    f"Total failed reads      : "
    f"{failed_reads}"
)

logging.info(
    f"Failure events          : "
    f"{failure_events}"
)

logging.info(
    f"Success rate            : "
    f"{success_rate:.3f}%"
)

logging.info(
    f"Diagnostic directory    : "
    f"{OUTPUT_DIR}"
)

logging.info("==============================================")