# YOLO11n(사람)과 YuNet(얼굴)의 ONNX 추론과 전·후처리. 두 모델이 같은 형식(박스 목록)으로 결과를 내도록 통일합니다.
from pathlib import Path
from time import perf_counter
import argparse
import sys

import cv2
import numpy as np


def check_model_file(model_path):
    path = Path(model_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")

    # Git LFS 포인터나 HTML 페이지를 모델로 저장한 경우 확인
    with path.open("rb") as file:
        header = file.read(256).lstrip()

    if header.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"This is a Git LFS pointer, not the model: {path}"
        )

    if header.lower().startswith((b"<!doctype html", b"<html")):
        raise RuntimeError(
            f"This is an HTML page, not an ONNX model: {path}"
        )

    return str(path)


def letterbox(frame, input_size):
    """비율을 유지해 축소/확대하고 남는 영역을 채운다."""
    height, width = frame.shape[:2]

    scale = min(input_size / width, input_size / height)
    new_width = max(1, min(input_size, round(width * scale)))
    new_height = max(1, min(input_size, round(height * scale)))

    resized = cv2.resize(frame, (new_width, new_height))

    pad_x = (input_size - new_width) // 2
    pad_y = (input_size - new_height) // 2

    canvas = np.full(
        (input_size, input_size, 3),
        114,
        dtype=np.uint8,
    )

    canvas[
        pad_y:pad_y + new_height,
        pad_x:pad_x + new_width
    ] = resized

    # 반올림된 실제 크기로 복원 비율 계산
    scale_x = new_width / width
    scale_y = new_height / height

    return canvas, (scale_x, scale_y, pad_x, pad_y)


def restore_box(box, transform, frame_shape):
    """모델 입력 좌표의 xyxy 박스를 원본 영상 좌표로 복원한다."""
    scale_x, scale_y, pad_x, pad_y = transform
    height, width = frame_shape[:2]

    x1, y1, x2, y2 = map(float, box)

    if not np.isfinite([x1, y1, x2, y2]).all():
        return None

    x1 = (x1 - pad_x) / scale_x
    x2 = (x2 - pad_x) / scale_x
    y1 = (y1 - pad_y) / scale_y
    y2 = (y2 - pad_y) / scale_y

    x1 = int(round(np.clip(x1, 0, width)))
    x2 = int(round(np.clip(x2, 0, width)))
    y1 = int(round(np.clip(y1, 0, height)))
    y2 = int(round(np.clip(y2, 0, height)))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


class InferenceBackend:
    """CPU backend. Timing includes input handoff and output allocation, not blob creation."""
    def __init__(self, model_path, input_size, engine="opencv", threads=4):
        self.engine = engine
        self.last_inference_ms = None
        if engine == "opencv":
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.output_names = list(self.net.getUnconnectedOutLayersNames())
            self.version = cv2.__version__
        elif engine == "onnxruntime":
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("Install with: python -m pip install onnxruntime") from error
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(threads)
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                model_path, sess_options=options, providers=["CPUExecutionProvider"])
            inputs = self.session.get_inputs()
            if len(inputs) != 1 or inputs[0].type != "tensor(float)":
                raise RuntimeError("Expected one float32 image input.")
            inp = inputs[0]
            expected = [1, 3, input_size, input_size]
            if len(inp.shape) != 4 or any(
                isinstance(d, int) and d != e for d, e in zip(inp.shape, expected)
            ):
                raise ValueError(f"Model input {inp.shape} does not match {expected}")
            self.input_name = inp.name
            self.output_names = [o.name for o in self.session.get_outputs()]
            self.version = ort.__version__
        else:
            raise ValueError("engine must be opencv or onnxruntime")

    def forward(self, blob):
        start = perf_counter()
        if self.engine == "opencv":
            self.net.setInput(blob)
            values = self.net.forward(self.output_names)
        else:
            values = self.session.run(self.output_names, {self.input_name: blob})
        self.last_inference_ms = (perf_counter() - start) * 1000
        return dict(zip(self.output_names, values))


class YuNetDetector:
    """Shared preprocessing/decoder for both engines; 12-output YuNet layout.

    Formula/NMS convention follows OpenCV 4.13 face_detect.cpp.
    Landmarks are requested but not decoded: this application uses boxes only.
    """
    def __init__(self, model_path, input_size=320, score_threshold=0.7,
                 nms_threshold=0.3, top_k=5000, engine="opencv", threads=4):
        self.input_size = int(input_size)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.backend = InferenceBackend(check_model_file(model_path), self.input_size,
                                        engine, threads)
        required = {f"{kind}_{stride}" for kind in ("cls", "obj", "bbox", "kps")
                    for stride in (8, 16, 32)}
        if not required.issubset(self.backend.output_names):
            raise RuntimeError(f"Unsupported YuNet outputs: {self.backend.output_names}")

    def detect(self, frame):
        image, transform = letterbox(frame, self.input_size)
        # YuNet: BGR, values 0..255; unlike YOLO, no RGB swap or /255.
        blob = cv2.dnn.blobFromImage(image, scalefactor=1.0, swapRB=False, crop=False)
        outputs = self.backend.forward(blob)
        boxes, scores = [], []
        for stride in (8, 16, 32):
            side = self.input_size // stride
            cls = np.asarray(outputs[f"cls_{stride}"]).reshape(-1)
            obj = np.asarray(outputs[f"obj_{stride}"]).reshape(-1)
            raw = np.asarray(outputs[f"bbox_{stride}"]).reshape(-1, 4)
            if len(cls) != side*side or len(obj) != len(cls) or len(raw) != len(cls):
                raise RuntimeError(f"YuNet output shape mismatch at stride {stride}")
            confidence = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
            selected = np.flatnonzero(np.isfinite(confidence)
                                     & (confidence >= self.score_threshold)
                                     & np.isfinite(raw).all(axis=1))
            for idx in selected:
                dx, dy, logw, logh = raw[idx]
                cx = np.float32((idx % side + float(dx)) * stride)
                cy = np.float32((idx // side + float(dy)) * stride)
                with np.errstate(over="ignore"):
                    width = np.float32(np.exp(float(logw)) * stride)
                    height = np.float32(np.exp(float(logh)) * stride)
                if not np.isfinite([width, height]).all() or min(width, height) <= 0:
                    continue
                boxes.append([float(np.float32(cx-width/2)), float(np.float32(cy-height/2)),
                              float(width), float(height)])
                scores.append(float(confidence[idx]))
        if not boxes:
            return []
        if len(boxes) == 1:
            keep = [0]
        else:
            # FaceDetectorYN uses truncated integer boxes for NMS only.
            nms_boxes = [[int(v) for v in box] for box in boxes]
            keep = np.asarray(cv2.dnn.NMSBoxes(
                nms_boxes, scores, self.score_threshold, self.nms_threshold,
                eta=1.0, top_k=self.top_k)).reshape(-1)
        detections = []
        for index in keep:
            x, y, w, h = boxes[int(index)]
            box = restore_box((x, y, x+w, y+h), transform, frame.shape)
            if box is not None:
                detections.append({"bbox": box, "score": scores[int(index)], "label": "face"})
        return detections


class YOLOONNXDetector:
    """
    지원 출력:
        [1, 84, N] 또는 [1, N, 84]

    COCO 80개 클래스, 별도 objectness 없음,
    NMS가 모델 내부에 포함되지 않은 YOLO11 검출 모델 기준.
    """

    def __init__(
        self,
        model_path,
        input_size=640,
        conf_threshold=0.35,
        nms_threshold=0.45,
        person_class_id=0,
        engine="opencv",
        threads=4,
    ):
        model_path = check_model_file(model_path)

        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.person_class_id = int(person_class_id)
        self.backend = InferenceBackend(model_path, self.input_size, engine, threads)

        if not 0 <= self.person_class_id < 80:
            raise ValueError("person_class_id must be between 0 and 79.")

    def detect(self, frame):
        image, transform = letterbox(frame, self.input_size)

        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        outputs = self.backend.forward(blob)
        if len(outputs) != 1:
            raise RuntimeError(f"Expected one YOLO output, got {len(outputs)}")
        output = np.asarray(next(iter(outputs.values())))

        if output.ndim != 3 or output.shape[0] != 1:
            raise RuntimeError(
                f"Unsupported YOLO output shape: {output.shape}"
            )

        pred = output[0]

        if pred.shape[0] == 84:
            pred = pred.T
        elif pred.shape[1] != 84:
            raise RuntimeError(
                f"Expected [1, 84, N] or [1, N, 84], "
                f"got {output.shape}. "
                "Check class count and NMS export settings."
            )

        person_scores = pred[:, 4 + self.person_class_id]
        selected = pred[
            np.isfinite(pred).all(axis=1)
            & (person_scores >= self.conf_threshold)
        ]

        boxes = []
        scores = []

        for row in selected:
            cx, cy, width, height = map(float, row[:4])

            if width <= 0 or height <= 0:
                continue

            # NMS는 모델 입력 좌표에서 수행
            boxes.append([
                cx - width / 2,
                cy - height / 2,
                width,
                height,
            ])
            scores.append(float(row[4 + self.person_class_id]))

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.conf_threshold,
            self.nms_threshold,
        )

        detections = []

        if indices is None or len(indices) == 0:
            return detections

        for index in np.asarray(indices).reshape(-1):
            index = int(index)
            x, y, width, height = boxes[index]

            box = restore_box(
                (x, y, x + width, y + height),
                transform,
                frame.shape,
            )

            if box is None:
                continue

            detections.append({
                "bbox": box,
                "score": scores[index],
                "label": "person",
            })

        return detections


def create_detector(name, model_dir, input_size, model_path=None, engine="opencv", threads=4):
    if input_size <= 0 or input_size % 32 or threads < 1:
        raise ValueError("input_size must be a positive multiple of 32; threads >= 1")
    cv2.setNumThreads(threads)
    model_dir = Path(model_dir)

    if name == "yunet":
        path = model_path or (
            model_dir / "face_detection_yunet_2026may.onnx"
        )
        return YuNetDetector(path, input_size=input_size, engine=engine, threads=threads)

    if name == "yolo":
        path = model_path or (model_dir / "yolo11n.onnx")
        return YOLOONNXDetector(path, input_size=input_size, engine=engine, threads=threads)

    raise ValueError("Model must be 'yunet' or 'yolo'.")


def draw_detections(frame, detections, model_name, detect_ms, fps):
    height, width = frame.shape[:2]

    # 画面中央の基準線
    cv2.line(
        frame,
        (width // 2, 0),
        (width // 2, height - 1),
        (255, 255, 0),
        1,
    )

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        xc = (x1 + x2) / 2
        yc = (y1 + y2) / 2

        cv2.rectangle(
            frame,
            (x1, y1),
            (min(x2, width - 1), min(y2, height - 1)),
            (0, 255, 0),
            2,
        )

        cv2.circle(
            frame,
            (round(xc), round(yc)),
            4,
            (0, 0, 255),
            -1,
        )

        label = (
            f"{detection['label']} "
            f"{detection['score']:.2f} "
            f"xc={xc:.0f}"
        )

        cv2.putText(
            frame,
            label,
            (x1, max(65, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )

    lines = [
        f"{model_name} | Count: {len(detections)}",
        f"Detect: {detect_ms:.1f} ms | Loop FPS: {fps:.1f}",
    ]

    for index, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (10, 22 + index * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )


def main():
    script_dir = Path(__file__).resolve().parent
    project_dir = (
        script_dir.parent if script_dir.name == "src" else script_dir
    )

    parser = argparse.ArgumentParser(
        description="PiCamera + YuNet / YOLO ONNX detection"
    )
    parser.add_argument(
        "--model",
        choices=["yunet", "yolo"],
        default="yunet",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=project_dir / "models",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional explicit ONNX model path",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=None,
        help="Square model input size",
    )
    parser.add_argument("--engine", choices=["opencv", "onnxruntime"], default="opencv")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    input_size = args.input_size
    if input_size is None:
        input_size = 320 if args.model == "yunet" else 192

    if input_size <= 0 or input_size % 32 != 0:
        parser.error("--input-size must be a positive multiple of 32.")

    print(f"Python: {sys.executable}", flush=True)
    print(f"OpenCV: {cv2.__version__}", flush=True)
    print(f"Model: {args.model}", flush=True)
    print(f"Input: {input_size} x {input_size}", flush=True)

    # 카메라 초기화 전에 모델 실행 여부를 확인
    detector = create_detector(
        args.model,
        args.model_dir,
        input_size,
        args.model_path,
        engine=args.engine, threads=args.threads,
    )

    print("Checking model inference...", flush=True)
    detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    print("Model check OK.", flush=True)

    from picamera2 import Picamera2

    camera = None
    started = False
    window_name = "Smart Fan - Detection"

    try:
        camera = Picamera2()
        config = camera.create_preview_configuration(
            main={
                "size": (640, 480),
                "format": "RGB888",
            }
        )
        camera.configure(config)
        camera.start()
        started = True

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 640, 480)

        print(
            "Camera started. Click the window and press q or Esc to quit.",
            flush=True,
        )

        fps = 0.0
        frame_count = 0
        fps_start = perf_counter()

        while True:
            # Picamera2의 RGB888 배열은 여기서 OpenCV BGR로 사용
            frame = camera.capture_array("main")

            detect_start = perf_counter()
            detections = detector.detect(frame)
            detect_ms = (perf_counter() - detect_start) * 1000

            draw_detections(
                frame,
                detections,
                args.model,
                detect_ms,
                fps,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            frame_count += 1
            now = perf_counter()
            elapsed = now - fps_start

            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = now

    finally:
        try:
            if camera is not None:
                try:
                    if started:
                        camera.stop()
                finally:
                    camera.close()
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        print(
            f"\nERROR ({type(error).__name__}): {error}",
            file=sys.stderr,
        )
        print(
            "Send the error above together with the printed OpenCV version.",
            file=sys.stderr,
        )
        sys.exit(1)
