"""Extends only the plain backdrop of the portrait. Pixels of the person are never changed.
Usage: python3 tools/make_hero.py (from the project root)"""
from PIL import Image
import numpy as np
SRC = np.asarray(Image.open("photos/original-portrait.webp").convert("RGB")).astype(float)
CUT = 812  # below this row her shoulders meet the photo edge, so no wider crop is possible
rng = np.random.default_rng(3)

def smooth(a, k):
    p = np.pad(a, ((k, k), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, 3)), p]), 0)
    return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)

def extend(name, left, right, top, y0=0, y1=CUT, x0=0, x1=864, q=90):
    src = SRC[y0:y1, x0:x1]
    h, w = src.shape[:2]
    # tall smoothing keeps the backdrop's own light falloff without streaks
    L, R = smooth(src[:, :12].mean(1), 24), smooth(src[:, -12:].mean(1), 24)
    out = np.zeros((h, left + w + right, 3))
    out[:, :left] = L[:, None]; out[:, left + w:] = R[:, None]; out[:, left:left + w] = src
    f = 40  # feather the outer backdrop columns into the extension
    t = np.linspace(0, 1, f)[None, :, None]
    out[:, left:left + f] = L[:, None] * (1 - t) + src[:, :f] * t
    out[:, left + w - f:left + w] = src[:, -f:] * (1 - t) + R[:, None] * t
    if top:
        T = smooth(out[:6].mean(0), 90)
        out = np.vstack([np.repeat(T[None], top, 0), out])
        g = np.linspace(0, 1, 16)[:, None, None]
        out[top:top + 16] = T[None] * (1 - g) + out[top:top + 16] * g
    noise = rng.normal(0, 1.5, out.shape[:2])[..., None]
    mask = np.ones(out.shape[:2]); mask[top:, left + f:left + w - f] = 0
    im = Image.fromarray(np.clip(out + noise * mask[..., None], 0, 255).round().astype("uint8"))
    im.save(f"photos/{name}.webp", quality=q, method=6); print(name, im.size)

extend("hero-a", 1010, 226, 90)
extend("hero-a-phone", 110, 110, 1500, y1=790)
extend("hero-b", 640, 660, 90)
extend("hero-c", 520, 180, 0, 262, 722)
