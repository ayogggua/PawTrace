# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-a05b3f72b8202e61
"""Decode the original YOLO26 one-to-one heads exported for the AX630C."""

import json
import math
from pathlib import Path
from types import SimpleNamespace


def letterbox(frame, size):
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    ratio = size / max(h, w)
    rw, rh = round(w * ratio), round(h * ratio)
    x, y = (size - rw) // 2, (size - rh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[y : y + rh, x : x + rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), (ratio, x, y, w, h)


def decode(outputs, geometry, conf, names, classes=None, max_det=300, agnostic=True):
    """Keep anchors above the configured score. YOLO26's end-to-end head needs no extra NMS."""
    import numpy as np

    ratio, left, top, width, height = geometry
    threshold = math.log(conf / (1 - conf))
    boxes = []
    for stride in (8, 16, 32):
        distances = outputs["bbox" + str(stride)][0]
        scores = outputs["scores" + str(stride)][0]
        if (
            scores.shape[:2] != distances.shape[:2]
            or scores.shape[2] != len(names)
            or distances.shape[2] != 4
        ):
            raise ValueError("YOLO26 输出形状异常")
        if agnostic:
            rows, cols = np.nonzero(scores.max(axis=2) > threshold)
            labels = scores[rows, cols].argmax(axis=1)
        else:
            rows, cols, labels = np.nonzero(scores > threshold)
        for y, x, c in zip(rows, cols, labels, strict=True):
            if classes is not None and c not in classes:
                continue
            lft, up, right, down = distances[y, x]
            x1 = max(0, ((x + 0.5 - lft) * stride - left) / ratio)
            x2 = min(width, ((x + 0.5 + right) * stride - left) / ratio)
            y1 = max(0, ((y + 0.5 - up) * stride - top) / ratio)
            y2 = min(height, ((y + 0.5 + down) * stride - top) / ratio)
            if x1 >= x2 or y1 >= y2:
                continue
            score = 1 / (1 + math.exp(-float(scores[y, x, c])))
            boxes.append(
                SimpleNamespace(
                    cls=c, conf=np.float32(score), xyxy=np.array([[x1, y1, x2, y2]], np.float32)
                )
            )
    boxes.sort(key=lambda b: -float(b.conf))
    return [SimpleNamespace(boxes=boxes[:max_det], names=names)]


class OnnxDetector:
    """Use the unquantized source of the board heads on the paired enrollment host."""

    def __init__(self, path):
        import onnxruntime as ort
        from edge import session_options

        labels = Path(path).parent.parent / "npu" / (Path(path).stem + ".json")
        self.names = {int(k): v for k, v in json.loads(labels.read_text()).items()}
        self.model = ort.InferenceSession(
            str(path), sess_options=session_options(ort), providers=["CPUExecutionProvider"]
        )
        self.outputs = [x.name for x in self.model.get_outputs()]

    def predict(self, frame, *, conf, imgsz, classes=None, max_det=300, agnostic_nms=False, **_options):
        import numpy as np

        rgb, geometry = letterbox(frame, imgsz)
        data = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        values = self.model.run(None, {"images": data})
        layers = {key: v.transpose(0, 2, 3, 1) for key, v in zip(self.outputs, values, strict=True)}
        return decode(layers, geometry, conf, self.names, classes, max_det, agnostic_nms)


class AxDetector:
    def __init__(self, path):
        from maix import nn

        self.names = {
            int(k): v for k, v in json.loads(Path(path).with_suffix(".json").read_text()).items()
        }
        self.model = nn.NN(model=str(path), dual_buff=False)

    def predict(self, frame, *, conf, imgsz, classes=None, max_det=300, agnostic_nms=False, **_options):
        from maix import image, tensor

        rgb, geometry = letterbox(frame, imgsz)
        img = image.from_bytes(imgsz, imgsz, image.Format.FMT_RGB888, rgb.tobytes())
        values = self.model.forward_image(img, [0, 0, 0], [1 / 255] * 3, copy_result=False, chw=False)
        if values is None:
            raise RuntimeError("本机检测器未返回结果")
        # MaixPy Tensors exposes keys() but does not implement Python dictionary iteration.
        names = values.keys()
        layers = {k: tensor.tensor_to_numpy_float32(values.get_tensor(k), copy=False) for k in names}
        return decode(layers, geometry, conf, self.names, classes, max_det, agnostic_nms)
