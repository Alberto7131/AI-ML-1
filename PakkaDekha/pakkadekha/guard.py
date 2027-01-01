"""The model that answers, and the guard that decides whether to trust it.

1. Reply, MiniModel, SmolVLM   models. Each has answer(photo, question) -> Reply
2. Guard                       turns doubt signals into a risk, and a risk into a decision
3. Assistant                   the whole journey from photo + question to a Decision
"""

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import vision
from .signals import REASONS, SIGNALS, Case, measure

# Built files. They are not committed: every machine builds its own.
BUILT = Path(os.getenv("PAKKADEKHA_BUILT") or Path(__file__).resolve().parent.parent / "built")

# ---------------------------------------------------------- 1. models that answer


@dataclass
class Reply:
    text: str
    confidence: float  # 0 to 1, the model's own opinion of itself
    topic: str = "object"  # object, colour or label


def topic_of(question: str) -> str:
    """Is the question about a colour, about a label, or about what the thing is?"""
    q = question.lower()
    if re.search(r"\bcolou?r\b", q):
        return "colour"
    if re.search(r"\b(say|read|label|written|text)\b", q):
        return "label"
    return "object"


class MiniModel:
    """Three small neural networks, one per topic. Like a large model, it ALWAYS answers,
    even when the photo is black or the thing you asked about isn't there."""

    name = "mini"

    def __init__(self):
        self.nets = {
            topic: make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=200, early_stopping=True, random_state=0))
            for topic in ("object", "colour", "label")
        }
        self.look = {"object": vision.shape_features, "colour": vision.colour_features, "label": vision.text_features}

    def fit(self, photos: list, scenes: list) -> "MiniModel":
        truth = {
            "object": [s.object for s in scenes],
            "colour": [s.colour for s in scenes],
            "label": [s.word for s in scenes],
        }
        for topic, net in self.nets.items():
            keep = [i for i, t in enumerate(truth[topic]) if t is not None]
            net.fit(np.stack([self.look[topic](photos[i]) for i in keep]), [truth[topic][i] for i in keep])
        shapes = np.stack([vision.shape_features(p) for p in photos])
        self.usual = PCA(40, random_state=0).fit(shapes)
        self.usual_error = float(np.percentile(self._strangeness(shapes), 95))
        return self

    def answer(self, photo, question: str) -> Reply:
        topic = topic_of(question)
        net = self.nets[topic]
        chances = net.predict_proba([self.look[topic](photo)])[0]
        best = int(chances.argmax())
        return Reply(str(net.classes_[best]).lower(), float(chances[best]), topic)

    def objects_seen(self, photo) -> dict[str, float]:
        net = self.nets["object"]
        chances = net.predict_proba([vision.shape_features(photo)])[0]
        return {str(name): float(c) for name, c in zip(net.classes_, chances)}

    def _strangeness(self, shapes: np.ndarray) -> np.ndarray:
        """How badly the usual patterns describe this photo."""
        rebuilt = self.usual.inverse_transform(self.usual.transform(shapes))
        return np.linalg.norm(shapes - rebuilt, axis=1)

    def unfamiliar(self, photo) -> float:
        error = self._strangeness(vision.shape_features(photo)[None])[0]
        return float(np.clip(error / self.usual_error - 0.6, 0, 1))


class SmolVLM:
    """A real vision-language model from Hugging Face. Optional: pip install -r requirements-vlm.txt"""

    name = "smolvlm"
    repo = "HuggingFaceTB/SmolVLM-256M-Instruct"

    def __init__(self):
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as error:
            raise RuntimeError("SmolVLM needs extra packages: pip install -r requirements-vlm.txt") from error
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.repo, size={"longest_edge": 512})
        self.net = AutoModelForImageTextToText.from_pretrained(self.repo).to(self.device).eval()

    def answer(self, photo, question: str) -> Reply:
        prompt = f"{question} Answer with one word or a short phrase."
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(chat, add_generation_prompt=True)
        inputs = self.processor(text=text, images=[photo], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.net.generate(
                **inputs, max_new_tokens=20, do_sample=False, output_scores=True, return_dict_in_generate=True
            )
        new = out.sequences[0, inputs["input_ids"].shape[1] :]
        words = self.processor.decode(new, skip_special_tokens=True).strip().strip(".").lower()
        log_chances = self.net.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        return Reply(words, float(log_chances.exp().mean()), topic_of(question))

    def objects_seen(self, photo) -> dict[str, float]:
        return {}  # not available yet, see the object-detector issue

    def unfamiliar(self, photo) -> float:
        return 0.0


# --------------------------------------------------------------------- 2. the guard


class Guard:
    """Learns from past mistakes how risky each doubt signal is."""

    def __init__(self, names=None):
        self.names = list(names or SIGNALS)
        self.limit = 0.5
        self.model = LogisticRegression(max_iter=1000)
        self.scale = StandardScaler()

    def _table(self, signals: list[dict]) -> np.ndarray:
        return np.array([[s[n] for n in self.names] for s in signals])

    def fit(self, signals: list[dict], wrong: np.ndarray) -> "Guard":
        self.model.fit(self.scale.fit_transform(self._table(signals)), wrong)
        return self

    def risk(self, signals: list[dict]) -> np.ndarray:
        """Chance that each answer is wrong, 0 to 1."""
        return self.model.predict_proba(self.scale.transform(self._table(signals)))[:, 1]

    def choose_limit(self, risks: np.ndarray, wrong: np.ndarray, allowed: float = 0.10) -> float:
        """Largest risk limit where at most `allowed` of the spoken answers are wrong."""
        order = np.argsort(risks)
        error = np.cumsum(wrong[order]) / np.arange(1, len(order) + 1)
        good = np.flatnonzero(error <= allowed)
        self.limit = float(risks[order][good[-1]]) if len(good) else 0.0
        return self.limit

    def main_doubt(self, signals: dict) -> str:
        """The signal that pushed this one risk up the most."""
        push = self.model.coef_[0] * self.scale.transform(self._table([signals]))[0]
        return self.names[int(push.argmax())]


class CautiousGuard(Guard):
    """Used when no guard has been trained for a model: averages its three most worrying signals."""

    def __init__(self):
        super().__init__()
        self.limit = 0.3

    def risk(self, signals):
        return np.sort(self._table(signals), axis=1)[:, -3:].mean(axis=1)

    def main_doubt(self, signals):
        return max(self.names, key=signals.get)


# ----------------------------------------------------------------- 3. the assistant

RISKY = re.compile(
    r"\b(medicines?|tablets?|pills?|dos(e|age)|syrup|expir\w*|allerg\w*|poison\w*|cash|money|rupees?|"
    r"currency|bank ?note|cross (the|this) (road|street)|traffic)\b",
    re.IGNORECASE,
)
# One physical action each, because "the image is blurry" does not help someone who can't see it.
TIPS = {
    "blur": "The photo is blurry. Hold the phone with both hands, keep still, and take it again.",
    "dark": "The photo is too dark. Turn on a light or the flash, and take it again.",
}
ASK_SOMEONE = "Try another side of the product, or ask someone you trust."
MAX_RETAKES = 2


@dataclass
class Decision:
    outcome: str  # answer, retake or refuse
    message: str  # what the user hears
    risk: float | None = None
    limit: float | None = None
    main_doubt: str | None = None
    signals: dict[str, float] = field(default_factory=dict)
    raw_answer: str | None = None  # what the AI would have said without the guard
    model: str = "mini"
    guard_trained: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def phrase(reply: Reply) -> str:
    """Never sounds certain, because it never is."""
    lead = {"colour": "It looks", "label": "The label seems to say"}.get(reply.topic, "It looks like:")
    return f"{lead} {reply.text}. This can be wrong."


class Assistant:
    def __init__(self, model=None, guard=None):
        self.model = model or joblib.load(BUILT / "mini.joblib")
        saved = BUILT / f"guard_{self.model.name}.joblib"
        self.guard = guard or (joblib.load(saved) if saved.exists() else CautiousGuard())

    def ask(self, photo, question: str, retakes: int = 0) -> Decision:
        question = question.strip() or "What is this?"
        if RISKY.search(question):  # checked before the model runs, on purpose
            return Decision(
                "refuse",
                "I can't be trusted with medicines, allergies, money or traffic. Please ask a person you trust.",
                main_doubt="risky_question",
                model=self.model.name,
            )
        reply = self.model.answer(photo, question)
        signals = measure(Case(photo, question, reply, self.model))
        risk = float(self.guard.risk([signals])[0])
        details = dict(
            risk=risk,
            limit=self.guard.limit,
            signals=signals,
            raw_answer=reply.text,
            model=self.model.name,
            guard_trained=not isinstance(self.guard, CautiousGuard),
        )
        if risk <= self.guard.limit:
            return Decision("answer", phrase(reply), **details)

        flaws = {name: check(photo) for name, check in vision.FLAWS.items()}
        flaw = max(flaws, key=flaws.get)
        if flaws[flaw] > 0.5:
            if retakes < MAX_RETAKES:
                return Decision("retake", TIPS[flaw], main_doubt=flaw, **details)
            return Decision("refuse", f"I still can't see it well enough. {ASK_SOMEONE}", main_doubt=flaw, **details)
        doubt = self.guard.main_doubt(signals)
        return Decision("refuse", f"I'm not sure, because {REASONS[doubt]}. {ASK_SOMEONE}", main_doubt=doubt, **details)
