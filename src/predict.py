"""Load a trained model and classify arbitrary images."""
import numpy as np
import torch
from PIL import Image, ImageOps

from .data import CLASSES, MEAN, STD
from .model import build_model


def load_model(path="models/cnn.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def _to_gray(img: Image.Image) -> Image.Image:
    """Grayscale, flattening any transparency onto white."""
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img.convert("RGBA"))
    return img.convert("L")


def _border_is_light(gray: Image.Image) -> bool:
    a = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return float(border.mean()) > 127


def preprocess(img: Image.Image, invert=None):
    """Turn any image into what the model was trained on.

    Fashion-MNIST items are light on a dark background, 28x28, grayscale.
    Photos are usually the opposite, so by default the colours are inverted
    when the image border is light (`invert=None` means auto-detect).

    Returns (tensor of shape 1x1x28x28, the 28x28 PIL image the model sees).
    """
    gray = _to_gray(ImageOps.exif_transpose(img))
    if invert is None:
        invert = _border_is_light(gray)
    if invert:
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    small = ImageOps.pad(gray, (28, 28), method=Image.LANCZOS, color=0)
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0)
    x = ((x - MEAN) / STD).reshape(1, 1, 28, 28)
    return x, small


@torch.no_grad()
def predict_image(model, img: Image.Image, invert=None, device="cpu"):
    """Return (probabilities as a length-10 numpy array, the 28x28 model input)."""
    x, small = preprocess(img, invert)
    probs = torch.softmax(model(x.to(device)), dim=1)[0].cpu().numpy()
    return probs, small


def top_k(probs: np.ndarray, k: int = 3):
    idx = np.argsort(probs)[::-1][:k]
    return [(CLASSES[i], float(probs[i])) for i in idx]