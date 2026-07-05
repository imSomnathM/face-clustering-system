from typing import List, NamedTuple, Optional

import torch
from PIL import Image
from facenet_pytorch import MTCNN


class DetectedFace(NamedTuple):
    face_tensor: torch.Tensor
    box: List[float]
    det_prob: float


class FaceDetector:

    def __init__(self, device="cpu", min_face_size=40):

        self.device = device

        self.mtcnn = MTCNN(
            keep_all=True,
            image_size=160,
            margin=40,          # Increased from 20
            min_face_size=min_face_size,
            thresholds=[0.7, 0.8, 0.9],
            factor=0.709,
            post_process=True,
            device=device,
        )

    def detect(self, image: Image.Image):

        boxes, probs = self.mtcnn.detect(image)

        if boxes is None:
            return []

        faces = self.mtcnn.extract(image, boxes, save_path=None)

        if faces is None:
            return []

        if faces.dim() == 3:
            faces = faces.unsqueeze(0)

        # -----------------------------
        # Remove background faces
        # -----------------------------

        areas = []

        for box in boxes:

            x1, y1, x2, y2 = box

            area = (x2 - x1) * (y2 - y1)

            areas.append(area)

        max_area = max(areas)

        results = []

        for face_tensor, box, prob, area in zip(faces, boxes, probs, areas):

            if face_tensor is None:
                continue

            if prob is None:
                continue

            # Ignore tiny background faces
            if area < max_area * 0.45:
                continue

            # Ignore weak detections
            if prob < 0.95:
                continue

            results.append(
                DetectedFace(
                    face_tensor=face_tensor,
                    box=box.tolist(),
                    det_prob=float(prob),
                )
            )

        return results

    @staticmethod
    def largest_face(faces):

        if not faces:
            return None

        def area(face):

            x1, y1, x2, y2 = face.box

            return (x2 - x1) * (y2 - y1)

        return max(faces, key=area)