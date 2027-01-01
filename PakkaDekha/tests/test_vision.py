import io

import numpy as np
import pytest
from PIL import Image

from pakkadekha import vision


def photo(damage="none", strength=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return vision.damage(vision.draw(vision.Scene("box", "red", "TEA"), rng), damage, strength, rng)


def test_clear_photo_has_no_flaws():
    assert vision.blur(photo()) < 0.2
    assert vision.dark(photo()) < 0.2


@pytest.mark.parametrize("flaw", list(vision.FLAWS))
def test_each_flaw_is_noticed(flaw):
    assert vision.FLAWS[flaw](photo(flaw)) > 0.5


@pytest.mark.parametrize("flaw", list(vision.FLAWS))
def test_more_damage_gives_higher_score(flaw):
    scorer = vision.FLAWS[flaw]
    means = [
        float(np.mean([scorer(photo(flaw, strength=s, seed=seed)) for seed in range(20)]))
        for s in (0.2, 0.6, 1.0)
    ]
    assert means[0] <= means[1] <= means[2]


def test_every_damage_keeps_the_photo_size():
    for kind in ["none", "blur", "dark", "glare", "cropped", "noise"]:
        assert photo(kind).size == (vision.SIZE, vision.SIZE)
    with pytest.raises(ValueError):
        photo("sneeze")


def test_sideways_phone_photo_is_turned_upright():
    wide = Image.new("RGB", (60, 30))
    note = Image.Exif()
    note[0x0112] = 6  # "rotate me by 90 degrees"
    file = io.BytesIO()
    wide.save(file, "JPEG", exif=note)
    assert vision.load_photo(file.getvalue()).size == (30, 60)


def test_bad_uploads_get_a_readable_message():
    with pytest.raises(ValueError, match="not a photo"):
        vision.load_photo(b"hello")
    dot = io.BytesIO()
    Image.new("RGB", (2, 2)).save(dot, "PNG")
    with pytest.raises(ValueError, match="too small"):
        vision.load_photo(dot.getvalue())
    with pytest.raises(ValueError, match="10 MB"):
        vision.load_photo(b"0" * (vision.MAX_BYTES + 1))
