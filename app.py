import time

import cv2
from ultralytics import YOLO


MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.55
IMAGE_SIZE = 800


def open_webcam(camera_index: int) -> cv2.VideoCapture:
    """Open the webcam with a Windows-friendly fallback."""

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index)

    return camera


def main() -> None:
    print("Loading YOLO model...")

    # Load the lightweight pretrained YOLO model.
    model = YOLO(MODEL_PATH)

    print("Opening webcam...")

    camera = open_webcam(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Close Camera, Zoom, Teams or any "
            "other application that may be using it."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    previous_time = time.perf_counter()

    print("Tracking started.")
    print("Press Q or Escape to close the window.")

    try:
        while camera.isOpened():
            success, frame = camera.read()

            if not success:
                print("Could not read a frame from the webcam.")
                break

            # Detect and track objects while maintaining IDs between frames.
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE_THRESHOLD,
                imgsz=640,
                verbose=False,
            )

            result = results[0]

            # Draw bounding boxes, object names, confidence and tracking IDs.
            annotated_frame = result.plot()

            current_time = time.perf_counter()
            elapsed_time = current_time - previous_time
            previous_time = current_time

            fps = 1 / elapsed_time if elapsed_time > 0 else 0
            object_count = len(result.boxes) if result.boxes is not None else 0

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {object_count}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                "Press Q to quit",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow(
                "CodeAlpha - Object Detection and Tracking",
                annotated_frame,
            )

            pressed_key = cv2.waitKey(1) & 0xFF

            if pressed_key == ord("q") or pressed_key == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Tracking stopped.")


if __name__ == "__main__":
    main()
