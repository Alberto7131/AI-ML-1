"""Everything that touches pixels.

1. load_photo       open a photo safely
2. Scene, draw      draw practice photos whose right answer we know
3. damage           spoil a photo the way a real camera does
4. blur, dark       quality checks: 0 = fine, 1 = very bad
5. *_features       turn a photo into numbers for the small model
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

SIZE = 224
OBJECTS = ["bottle", "box", "cup", "can", "book", "bag"]
COLOURS = {
    "red": (200, 45, 45),
    "green": (50, 150, 70),
    "blue": (50, 90, 190),
    "yellow": (225, 190, 45),
    "white": (232, 232, 226),
}
WORDS = ["MILK", "TEA", "RICE", "SALT", "SOAP", "JAM"]
BACKGROUNDS = [(188, 168, 140), (150, 150, 155), (120, 100, 85), (175, 185, 190)]
MAX_BYTES = 10 * 1024 * 1024


# ---------------------------------------------------------------- 1. loading


def load_photo(data: bytes) -> Image.Image:
    """Bytes from an upload -> an upright RGB photo. Raises ValueError with a readable message."""
    if len(data) > MAX_BYTES:
        raise ValueError("This photo is larger than 10 MB. Please send a smaller one.")
    try:
        photo = Image.open(io.BytesIO(data))
        # Phones store "turn me sideways" as a note (EXIF) instead of turning the pixels.
        photo = ImageOps.exif_transpose(photo).convert("RGB")
    except Exception as error:
        raise ValueError("This file is not a photo I can open. Try a JPG or PNG.") from error
    if min(photo.size) < 16:
        raise ValueError("This photo is too small to see anything. Try another one.")
    photo.thumbnail((1024, 1024))
    return photo


def square(photo: Image.Image) -> Image.Image:
    """Centre-crop to the size the small model works with."""
    return ImageOps.fit(photo, (SIZE, SIZE))


# --------------------------------------------------- 2. drawing practice photos


@dataclass
class Scene:
    """What is really in a practice photo. The guard never gets to see this."""

    object: str
    colour: str
    word: str | None  # None = the product has no label
    damage: str = "none"
    strength: float = 0.0


def random_scene(rng: np.random.Generator, damages=("none",)) -> Scene:
    return Scene(
        object=str(rng.choice(OBJECTS)),
        colour=str(rng.choice(list(COLOURS))),
        word=None if rng.random() < 0.15 else str(rng.choice(WORDS)),
        damage=str(rng.choice(damages)),
        strength=float(rng.uniform(0.2, 1.0)),
    )


def draw(scene: Scene, rng: np.random.Generator) -> Image.Image:
    """Draw one product on a table, with random size, place, tilt and light."""
    base = np.array(BACKGROUNDS[rng.integers(len(BACKGROUNDS))]) + rng.integers(-15, 16, 3)
    photo = Image.new("RGB", (SIZE, SIZE), tuple(int(c) for c in base))
    pen = ImageDraw.Draw(photo)
    pen.rectangle([0, 165, SIZE, SIZE], fill=tuple(int(c * 0.8) for c in base))
    for _ in range(rng.integers(0, 4)):  # clutter in the background
        x, y, r = rng.integers(0, SIZE), rng.integers(0, 150), rng.integers(8, 22)
        pen.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c) for c in rng.integers(60, 220, 3)))

    fill = tuple(int(np.clip(c + rng.integers(-18, 19), 0, 255)) for c in COLOURS[scene.colour])
    dark = tuple(int(c * 0.6) for c in fill)
    product = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    pen = ImageDraw.Draw(product)
    if scene.object == "bottle":
        pen.rectangle([99, 28, 125, 70], fill=dark)
        pen.rounded_rectangle([77, 62, 147, 196], 16, fill=fill, outline=dark, width=3)
    elif scene.object == "box":
        pen.polygon([(58, 74), (78, 54), (184, 54), (166, 74)], fill=dark)
        pen.rectangle([58, 74, 166, 190], fill=fill, outline=dark, width=3)
    elif scene.object == "cup":
        pen.arc([138, 92, 192, 156], -100, 100, fill=dark, width=10)
        pen.polygon([(58, 74), (158, 74), (146, 186), (70, 186)], fill=fill, outline=dark)
        pen.ellipse([58, 62, 158, 86], fill=dark)
    elif scene.object == "can":
        pen.rectangle([68, 58, 156, 184], fill=fill)
        pen.ellipse([68, 172, 156, 196], fill=fill)
        pen.ellipse([68, 46, 156, 70], fill=(190, 190, 195), outline=dark, width=3)
    elif scene.object == "book":
        pen.rectangle([52, 46, 172, 188], fill=fill, outline=dark, width=3)
        pen.rectangle([52, 46, 68, 188], fill=dark)
    else:  # bag
        pen.arc([82, 26, 142, 96], 180, 360, fill=dark, width=8)
        pen.polygon([(66, 62), (158, 62), (178, 192), (46, 192)], fill=fill, outline=dark)
    if scene.word:
        pen.rectangle([78, 108, 146, 146], fill=(248, 246, 238))
        font = ImageFont.load_default(size=22)
        pen.text((112, 127), scene.word, fill=(25, 25, 30), font=font, anchor="mm")

    scale = rng.uniform(0.85, 1.12)
    product = product.rotate(rng.uniform(-9, 9), resample=Image.Resampling.BICUBIC)
    side = int(SIZE * scale)
    product = product.resize((side, side))
    corner = (SIZE - side) // 2
    photo.paste(product, (corner + int(rng.integers(-14, 15)), corner + int(rng.integers(-10, 11))), product)
    pixels = np.asarray(photo, float) * rng.uniform(0.82, 1.1) + rng.normal(0, 4, (SIZE, SIZE, 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


# ------------------------------------------------------------- 3. damaging photos


def damage(photo: Image.Image, kind: str, strength: float, rng: np.random.Generator) -> Image.Image:
    """Spoil a photo. strength goes from 0 (barely) to 1 (badly)."""
    if kind == "none":
        return photo
    if kind == "blur":
        return photo.filter(ImageFilter.GaussianBlur(1 + 8 * strength))
    pixels = np.asarray(photo, float)
    if kind == "dark":
        pixels = pixels * (0.45 - 0.4 * strength) + rng.normal(0, 7, pixels.shape)
    elif kind == "glare":
        y, x = np.mgrid[0:SIZE, 0:SIZE]
        cy, cx = rng.uniform(60, 165, 2)
        spot = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (25 + 50 * strength) ** 2))
        pixels = pixels + 420 * spot[..., None]
    elif kind == "cropped":
        shift = int(SIZE * (0.15 + 0.4 * strength)) * int(rng.choice([-1, 1]))
        pixels = np.roll(pixels, shift, axis=1)
        if shift > 0:
            pixels[:, :shift] = pixels[:, shift : shift + 1]
        else:
            pixels[:, shift:] = pixels[:, shift - 1 : shift]
    elif kind == "noise":
        pixels = pixels + rng.normal(0, 20 + 70 * strength, pixels.shape)
    else:
        raise ValueError(f"Unknown damage: {kind}")
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


# -------------------------------------------------------------- 4. quality checks


def _grey(photo: Image.Image, side: int = SIZE) -> np.ndarray:
    return np.asarray(ImageOps.fit(photo, (side, side)).convert("L"), float) / 255


def blur(photo: Image.Image) -> float:
    """Sharp photos have sudden jumps between neighbouring pixels. Blurry ones don't."""
    grey = _grey(photo)
    jumps = np.abs(np.diff(grey, axis=1))
    sharpest = np.percentile(jumps, 99.5) / (grey.std() + 0.02)
    # 1.3 is the softest edge in our clear photos, 0.12 the softest in our worst ones.
    return float(np.clip(np.log(1.3 / (sharpest + 1e-6)) / np.log(1.3 / 0.12), 0, 1))


def dark(photo: Image.Image) -> float:
    return float(np.clip((0.38 - _grey(photo).mean()) / 0.30, 0, 1))


# Faults a new photo could fix. Each needs a matching tip in guard.TIPS.
FLAWS = {"blur": blur, "dark": dark}


# ------------------------------------------------------ 5. features for the mini model


def shape_features(photo: Image.Image) -> np.ndarray:
    """Edge directions in an 8 x 8 grid. Describes shape and ignores colour."""
    grey = _grey(photo, 96)
    dy, dx = np.gradient(grey)
    strength = np.hypot(dx, dy)
    direction = ((np.arctan2(dy, dx) % np.pi) / np.pi * 6).astype(int) % 6
    cells = np.zeros((8, 8, 6))
    rows, cols = np.mgrid[0:96, 0:96] // 12
    np.add.at(cells, (rows, cols, direction), strength)
    return (cells / (np.linalg.norm(cells) + 1e-6)).ravel()


def colour_features(photo: Image.Image) -> np.ndarray:
    """Average colour in a 5 x 5 grid over the middle of the photo."""
    middle = square(photo).crop((52, 50, 172, 190)).resize((5, 5), Image.Resampling.BOX)
    return (np.asarray(middle, float) / 255).ravel()


def text_features(photo: Image.Image) -> np.ndarray:
    """Small grey picture of the place where a label usually is."""
    middle = square(photo).crop((52, 86, 172, 168)).convert("L").resize((48, 32))
    grey = np.asarray(middle, float) / 255
    return ((grey - grey.mean()) / (grey.std() + 0.05)).ravel() / 3
