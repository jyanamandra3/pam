import argparse
import json
from pathlib import Path

import cv2

from config_loader import Config


def define_line(source, name):
    pts = []

    def mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cap = cv2.VideoCapture(source)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read {name}")

    win = f"{name} setup"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse)

    print(f"\n{name}: Click 2 points | S or Q = Save | ESC = Cancel\n")

    while True:
        img = frame.copy()

        if len(pts) == 2:
            cv2.line(img, pts[0], pts[1], (0, 255, 0), 2)

        cv2.imshow(win, img)
        k = cv2.waitKey(1) & 0xFF

        # Save (S or Q)
        if (k == ord("s") or k == ord("q")) and len(pts) == 2:
            break

        # Cancel
        if k == 27:
            cv2.destroyAllWindows()
            return None

    cv2.destroyAllWindows()

    return {"line": [list(pts[0]), list(pts[1])]}


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("camera", nargs="?", help="Name of a single camera to calibrate")
    args = parser.parse_args()
    cfg = Config()
    output = Path(cfg.line_config)
    lines = json.loads(output.read_text()) if output.is_file() else {}
    cameras = [cam for cam in cfg.cameras if args.camera is None or cam["name"] == args.camera]
    if args.camera and not cameras:
        parser.error(f"Unknown camera: {args.camera}")

    calibrated = set()
    for camera in cameras:
        key = camera["line"]
        if key in calibrated:
            continue
        line = define_line(camera["source"], camera["name"])
        if line is None:
            break
        lines[key] = line
        calibrated.add(key)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(lines, indent=2) + "\n")
        print(f"Saved {key} to {output}")
