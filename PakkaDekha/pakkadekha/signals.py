"""Doubt signals. Each one looks for a single sign that the answer may be made up.

A signal is a function that takes a Case and returns a number from 0 (fine) to 1 (worrying).
To add one, write the function and put @signal("its name", "why it worries us") above it.
`python -m pakkadekha build` then learns how much to trust it. To show it nicely on the page,
also add its name to SIGNAL_NAMES in frontend/src/Results.jsx.

A signal must never use the true answer or the kind of damage. Real photos don't come with those.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

from . import vision

SIGNALS: dict[str, Callable] = {}
REASONS: dict[str, str] = {}


@dataclass
class Case:
    photo: Image.Image
    question: str
    reply: Any  # guard.Reply: text, confidence, topic
    model: Any  # the model that gave the reply


def signal(name: str, reason: str):
    def register(function):
        SIGNALS[name] = function
        REASONS[name] = reason
        return function

    return register


def measure(case: Case) -> dict[str, float]:
    """Run every signal on one case."""
    return {name: float(np.clip(check(case), 0, 1)) for name, check in SIGNALS.items()}


@signal("blur", "the photo is blurry")
def blur(case: Case) -> float:
    return vision.blur(case.photo)


@signal("dark", "the photo is too dark")
def dark(case: Case) -> float:
    return vision.dark(case.photo)


@signal("unsure", "the AI itself was not confident")
def unsure(case: Case) -> float:
    return 1 - case.reply.confidence


@signal("changes_mind", "the AI gave different answers to small variations of the same photo")
def changes_mind(case: Case) -> float:
    """Ask again about slightly changed copies. A model that really sees the answer repeats it."""
    photo = case.photo
    w, h = photo.size
    copies = [
        photo.crop((int(w * 0.05), 0, w, h)),
        photo.crop((0, int(h * 0.05), int(w * 0.95), h)),
        photo.crop((int(w * 0.04), int(h * 0.04), int(w * 0.96), int(h * 0.96))),
        ImageEnhance.Brightness(photo).enhance(1.25),
        photo.rotate(4, fillcolor=photo.getpixel((0, 0))),
    ]
    answers = [case.model.answer(copy, case.question).text for copy in copies]
    return float(np.mean([a != case.reply.text for a in answers]))


def objects_named(question: str) -> list[str]:
    """Which known products does the question mention? In "Can you read this?", can is not a product."""
    words = re.sub(r"(?<!\bthe )(?<!\bthis )(?<!\bthat )(?<!\ba )\bcan\b", " ", question.lower())
    return [o for o in vision.OBJECTS if re.search(rf"\b{o}\b", words)]


@signal("object_missing", "I could not find the thing you asked about")
def object_missing(case: Case) -> float:
    """"What colour is the cup?" makes no sense if there is no cup."""
    asked = objects_named(case.question)
    chances = case.model.objects_seen(case.photo)
    if not asked or not chances:
        return 0.0
    return 1 - max(chances.get(o, 0.0) for o in asked)


@signal("unfamiliar", "this photo looks unlike anything the AI was trained on")
def unfamiliar(case: Case) -> float:
    return case.model.unfamiliar(case.photo)
