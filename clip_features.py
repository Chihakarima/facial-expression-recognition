"""Embeddings CLIP (modèle pré-entraîné, non ré-entraîné) et pondération des trois blocs."""
import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from transformers import CLIPModel, CLIPProcessor

CLIP_NAME = "openai/clip-vit-base-patch32"


def charger_clip():
    return CLIPModel.from_pretrained(CLIP_NAME).eval(), CLIPProcessor.from_pretrained(CLIP_NAME)


@torch.no_grad()
def clip_embeddings(images, clip, proc, batch=64):
    out = []
    for i in range(0, len(images), batch):
        px = proc(images=[im.convert("RGB") for im in images[i:i + batch]], return_tensors="pt")["pixel_values"]
        feat = clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)
        out.append((feat / feat.norm(dim=-1, keepdim=True)).numpy())
    return np.vstack(out)


class BlocksWeight(BaseEstimator, TransformerMixin):
    """Pondère trois blocs : [HOG+LBP | landmarks | CLIP] (poids HOG+LBP = 1)."""

    def __init__(self, n_a=0, n_b=0, w_lm=1.0, w_clip=1.0):
        self.n_a, self.n_b, self.w_lm, self.w_clip = n_a, n_b, w_lm, w_clip

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.n_a:self.n_a + self.n_b] *= self.w_lm
        X[:, self.n_a + self.n_b:] *= self.w_clip
        return X
