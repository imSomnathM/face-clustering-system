"""
Embedding extraction module.

Uses InceptionResnetV1 pretrained on VGGFace2 (via facenet-pytorch) to turn
each aligned 160x160 face crop into a 512-dimensional identity embedding.
Embeddings are L2-normalized so that cosine distance is a well-behaved
similarity measure for clustering: two crops of the same person, even under
different lighting/angle/expression, land close together in this space,
while different people land far apart.
"""
import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1


class FaceEmbedder:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    @torch.no_grad()
    def embed(self, face_tensor: torch.Tensor) -> np.ndarray:
        """face_tensor: 3x160x160, already normalized by MTCNN.extract()."""
        batch = face_tensor.unsqueeze(0).to(self.device)
        emb = self.model(batch)
        emb = F.normalize(emb, p=2, dim=1)
        return emb.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def embed_batch(self, face_tensors: torch.Tensor) -> np.ndarray:
        """face_tensors: Nx3x160x160, for faster batched inference."""
        batch = face_tensors.to(self.device)
        emb = self.model(batch)
        emb = F.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy()
