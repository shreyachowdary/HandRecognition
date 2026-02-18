"""Real-time webcam inference using OpenCV."""

import time
from pathlib import Path

import cv2
import numpy as np

from src.config import EXPORTED_MODEL_DIR, LABELS_PATH
from src.inference.predict import load_model_and_labels, predict_single
from src.inference.preprocess import preprocess_image


def center_crop(frame: np.ndarray, size: int = 224) -> np.ndarray:
    """Center crop frame to square."""
    h, w = frame.shape[:2]
    s = min(h, w, size)
    y = (h - s) // 2
    x = (w - s) // 2
    return frame[y : y + s, x : x + s]


def run_webcam(
    model_dir: Path = EXPORTED_MODEL_DIR,
    labels_path: Path = LABELS_PATH,
    camera_id: int = 0,
) -> None:
    """Run real-time webcam inference with FPS overlay."""
    try:
        model_or_infer, labels = load_model_and_labels(model_dir, labels_path)
    except FileNotFoundError as e:
        print(str(e))
        print("Run: python -m src.train_tf, then scripts/export_latest.py, then try again.")
        return

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    fps_history = []
    print("Press 'q' to quit. Webcam window will open...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        cropped = center_crop(frame, size=min(frame.shape[:2]))
        pred_label, confidence, _ = predict_single(cropped, model_or_infer, labels, top_k=1)
        t1 = time.perf_counter()

        fps = 1.0 / (t1 - t0)
        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        # Overlay
        cv2.putText(
            frame,
            f"{pred_label}: {confidence:.2f}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {avg_fps:.1f}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()
