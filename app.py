import time

import cv2
from ultralytics import YOLO


MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.55
IMAGE_SIZE = 800

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

WINDOW_NAME = "CodeAlpha - Object Detection and Tracking"
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 650


def open_webcam(camera_index: int) -> cv2.VideoCapture:
    """Open the webcam with a Windows-friendly fallback."""

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index)

    return camera


def main() -> None:
    print("Loading YOLO model...")

    model = YOLO(MODEL_PATH)

    print("Opening webcam...")

    camera = open_webcam(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Close Camera, Zoom, Teams, "
            "or any other application that may be using it."
        )

    # Request HD resolution from the webcam.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    # Create a window that can be resized manually.
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        WINDOW_NAME,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
    )

    previous_time = time.perf_counter()
    fullscreen = False

    print("Tracking started.")
    print("Press Q or Escape to close.")
    print("Press F to toggle fullscreen.")

    try:
        while camera.isOpened():
            success, frame = camera.read()

            if not success:
                print("Could not read a frame from the webcam.")
                break

            # Detect and track objects while maintaining IDs.
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE_THRESHOLD,
                iou=0.45,
                imgsz=IMAGE_SIZE,
                verbose=False,
            )

            result = results[0]

            # Draw object boxes, labels, confidence and tracking IDs.
            annotated_frame = result.plot(
                labels=True,
                conf=True,
            )

            current_time = time.perf_counter()
            elapsed_time = current_time - previous_time
            previous_time = current_time

            fps = 1 / elapsed_time if elapsed_time > 0 else 0

            object_count = (
                len(result.boxes)
                if result.boxes is not None
                else 0
            )

            # Draw a background panel for readable information.
            overlay = annotated_frame.copy()

            cv2.rectangle(
                overlay,
                (10, 10),
                (250, 115),
                (0, 0, 0),
                -1,
            )

            cv2.addWeighted(
                overlay,
                0.60,
                annotated_frame,
                0.40,
                0,
                annotated_frame,
            )

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {object_count}",
                (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                "Q: Quit | F: Fullscreen",
                (25, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            # WINDOW_NORMAL automatically scales the frame to fit
            # whenever you resize the application window.
            cv2.imshow(WINDOW_NAME, annotated_frame)

            pressed_key = cv2.waitKey(1) & 0xFF

            if pressed_key == ord("q") or pressed_key == 27:
                break

            if pressed_key == ord("f"):
                fullscreen = not fullscreen

                if fullscreen:
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN,
                    )
                else:
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_NORMAL,
                    )

                    cv2.resizeWindow(
                        WINDOW_NAME,
                        WINDOW_WIDTH,
                        WINDOW_HEIGHT,
                    )

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Tracking stopped.")


if __name__ == "__main__":
    main()