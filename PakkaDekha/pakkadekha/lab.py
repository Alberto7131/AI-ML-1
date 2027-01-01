"""The lab: make data, train, test, and the command line.

python -m pakkadekha build               train everything (one to three minutes)
python -m pakkadekha evaluate            how good is the guard? prints the results table
python -m pakkadekha ask photo.jpg "What is this?"
python -m pakkadekha data --out data/practice --n 200
python -m pakkadekha serve               start the web app
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from . import vision
from .guard import BUILT, Assistant, Guard, MiniModel, Reply, SmolVLM
from .signals import Case, measure

# Damage the guard learns from, and damage it has never seen before the test.
SEEN = ("none", "blur", "dark")
UNSEEN = ("glare", "cropped", "noise")
# Every split draws its own photos from its own seed, so none share a photo.
SEEDS = {"model": 1, "guard": 2, "limit": 3, "test_seen": 4, "test_unseen": 5, "test_clean": 6, "practice": 7}
SIZES = {"model": 4000, "guard": 1200, "limit": 800, "test_seen": 800, "test_unseen": 800, "test_clean": 800, "practice": 200}


# ------------------------------------------------------------------------- 1. data


@dataclass
class Item:
    photo: Image.Image
    question: str
    answers: list[str]  # ten answers from ten people, like VizWiz. Practice photos repeat one.
    answerable: bool
    scene: vision.Scene | None = None


def practice_item(rng: np.random.Generator, damages) -> Item:
    scene = vision.random_scene(rng, damages)
    photo = vision.damage(vision.draw(scene, rng), scene.damage, scene.strength, rng)
    topic = rng.choice(["object", "colour", "label"])
    asked = scene.object
    if topic != "object" and rng.random() < 0.15:  # ask about something that isn't there
        asked = str(rng.choice([o for o in vision.OBJECTS if o != scene.object]))
    question, truth = {
        "object": ("What is this?", scene.object),
        "colour": (f"What colour is the {asked}?", scene.colour),
        "label": (f"What does the label on the {asked} say?", scene.word),
    }[topic]
    answerable = asked == scene.object and truth is not None
    answer = truth.lower() if answerable else "unanswerable"
    return Item(photo, question, [answer] * 10, answerable, scene)


def practice_set(split: str, size: int | None = None) -> list[Item]:
    """The same split always gives the same photos."""
    rng = np.random.default_rng(SEEDS[split])
    damages = {"test_unseen": UNSEEN, "test_clean": ("none",), "model": ("none",), "practice": SEEN + UNSEEN}.get(split, SEEN)
    return [practice_item(rng, damages) for _ in range(size or SIZES[split])]


def save_vizwiz(items: list[Item], folder: Path, split: str = "val") -> None:
    """Write items to disk in the VizWiz-VQA layout: <split>/*.jpg and Annotations/<split>.json"""
    (folder / split).mkdir(parents=True, exist_ok=True)
    (folder / "Annotations").mkdir(exist_ok=True)
    rows = []
    for i, item in enumerate(items):
        name = f"practice_{split}_{i:05d}.jpg"
        item.photo.save(folder / split / name, quality=88)
        rows.append({
            "image": name,
            "question": item.question,
            "answers": [{"answer": a, "answer_confidence": "yes"} for a in item.answers],
            "answer_type": "other" if item.answerable else "unanswerable",
            "answerable": int(item.answerable),
        })
    (folder / "Annotations" / f"{split}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def load_vizwiz(folder: Path, split: str = "val", limit: int | None = None, skip: int = 0) -> list[Item]:
    """Read practice data or the real VizWiz-VQA download. Both use the same layout."""
    rows = json.loads((Path(folder) / "Annotations" / f"{split}.json").read_text(encoding="utf-8"))
    rows = rows[skip : skip + limit if limit else None]
    return [
        Item(
            vision.load_photo((Path(folder) / split / row["image"]).read_bytes()),
            row["question"],
            [a["answer"] for a in row["answers"]],
            bool(row["answerable"]),
        )
        for row in rows
    ]


def is_wrong(reply: Reply, item: Item) -> bool:
    """Wrong = no human gave this answer, or most agreed that nobody could answer."""
    if not item.answerable:
        return True
    people = Counter(a.strip().lower() for a in item.answers)
    return people[reply.text.strip().lower()] == 0


# --------------------------------------------------------------------- 2. training


def collect(model, items: list[Item]) -> tuple[list[dict], np.ndarray]:
    """Let the model answer everything. Returns the doubt signals and which answers were wrong."""
    signals, wrong = [], []
    for item in items:
        reply = model.answer(item.photo, item.question)
        signals.append(measure(Case(item.photo, item.question, reply, model)))
        wrong.append(is_wrong(reply, item))
    return signals, np.array(wrong)


def build(quick: bool = False) -> None:
    """Train the mini model, then the guard, then pick the risk limit. Three separate sets of photos."""
    shrink = 5 if quick else 1
    size = {name: n // shrink for name, n in SIZES.items()}
    BUILT.mkdir(exist_ok=True)
    print(f"1/3 Drawing {size['model']} photos and training the mini model")
    items = practice_set("model", size["model"])
    model = MiniModel().fit([i.photo for i in items], [i.scene for i in items])
    joblib.dump(model, BUILT / "mini.joblib")
    print("2/3 Teaching the guard from the model's mistakes")
    guard = Guard().fit(*collect(model, practice_set("guard", size["guard"])))
    print("3/3 Choosing the risk limit")
    signals, wrong = collect(model, practice_set("limit", size["limit"]))
    guard.choose_limit(guard.risk(signals), wrong)
    joblib.dump(guard, BUILT / "guard_mini.joblib")
    print(f"Done. Saved in {BUILT}. Next: python -m pakkadekha serve")


def build_from_folder(model, folder: Path, limit: int) -> None:
    """Train a guard for any model on a VizWiz-style folder."""
    items = load_vizwiz(folder, limit=limit)
    half = len(items) // 2
    signals, wrong = collect(model, items[:half])
    if wrong.all() or not wrong.any():
        raise SystemExit("The model got every photo right, or every photo wrong. Use a larger --limit.")
    guard = Guard().fit(signals, wrong)
    signals, wrong = collect(model, items[half:])
    guard.choose_limit(guard.risk(signals), wrong)
    BUILT.mkdir(exist_ok=True)
    joblib.dump(guard, BUILT / f"guard_{model.name}.joblib")
    print(f"Saved a guard for {model.name}, trained on {half} photos.")


# ------------------------------------------------------------------- 3. evaluation


def error_at(risks: np.ndarray, wrong: np.ndarray, share: float) -> float:
    """If we only speak the least risky `share` of answers, how many of those are wrong?"""
    keep = np.argsort(risks, kind="stable")[: max(1, round(len(risks) * share))]
    return float(wrong[keep].mean())


def area(risks: np.ndarray, wrong: np.ndarray) -> float:
    """Average error over every possible share of answers (AURC). Lower is better."""
    ordered = wrong[np.argsort(risks, kind="stable")]
    return float((np.cumsum(ordered) / np.arange(1, len(ordered) + 1)).mean())


def gain_range(a: np.ndarray, b: np.ndarray, wrong: np.ndarray, share=0.7, rounds=1000) -> tuple[float, float]:
    """95% range for how much lower a's error is than b's, by re-drawing the test photos."""
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(rounds):
        pick = rng.integers(0, len(wrong), len(wrong))
        gains.append(error_at(b[pick], wrong[pick], share) - error_at(a[pick], wrong[pick], share))
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def compare(guard: Guard, signals: list[dict], wrong: np.ndarray) -> dict:
    """Score the full guard next to simpler ideas on the same answers."""
    column = {n: np.array([s[n] for s in signals]) for n in signals[0]}
    fused = guard.risk(signals)
    rivals = {
        "random": np.random.default_rng(0).random(len(wrong)),
        "photo quality only": np.maximum(column["blur"], column["dark"]),
        "AI confidence only": column["unsure"],
        "PakkaDekha guard": fused,
        "perfect guard (impossible)": wrong.astype(float),
    }
    spoken = fused <= guard.limit
    low, high = gain_range(fused, column["unsure"], wrong)
    return {
        "photos": len(wrong),
        "always_answer_error": float(wrong.mean()),
        "guards": {
            name: {"error_at_70": error_at(r, wrong, 0.7), "error_at_90": error_at(r, wrong, 0.9), "area": area(r, wrong)}
            for name, r in rivals.items()
        },
        "at_limit": {
            "answered": float(spoken.mean()),
            "wrong_but_spoken": int((spoken & wrong).sum()),
            "error_when_spoken": float(wrong[spoken].mean()) if spoken.any() else 0.0,
            "right_but_withheld": int((~spoken & ~wrong).sum()),
        },
        "gain_over_confidence_at_70": [low, high],
        "signal_auc": {
            n: float(roc_auc_score(wrong, c)) if 0 < wrong.sum() < len(wrong) else None for n, c in column.items()
        },
    }


def evaluate(quick: bool = False) -> dict:
    helper = Assistant()
    results = {}
    for split, title in [
        ("test_clean", "Clean photos"),
        ("test_seen", "Blurry and dark photos (kinds of damage it was trained on)"),
        ("test_unseen", "Glare, cropped and noisy photos (damage it never saw)"),
    ]:
        items = practice_set(split, SIZES[split] // (5 if quick else 1))
        results[split] = {"title": title, **compare(helper.guard, *collect(helper.model, items))}
    (BUILT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def as_markdown(results: dict) -> str:
    lines = []
    for r in results.values():
        end, (low, high) = r["at_limit"], r["gain_over_confidence_at_70"]
        verdict = "a clear gain" if low > 0 else "a clear loss" if high < 0 else "no clear difference"
        lines += [
            f"### {r['title']}",
            "",
            f"{r['photos']} photos. If the AI always answers, {r['always_answer_error']:.1%} of its answers are wrong.",
            "",
            "| Who decides when to stay quiet | Wrong when 70% are answered | Wrong when 90% are answered | Area (lower is better) |",
            "|---|---|---|---|",
            *(f"| {n} | {g['error_at_70']:.1%} | {g['error_at_90']:.1%} | {g['area']:.3f} |" for n, g in r["guards"].items()),
            "",
            f"At its chosen limit the guard answers {end['answered']:.0%} of questions and {end['error_when_spoken']:.1%} of "
            f"those are wrong. {end['wrong_but_spoken']} wrong answers still got through, and "
            f"{end['right_but_withheld']} right answers were held back.",
            "",
            f"Compared with AI confidence alone at 70%: {verdict} "
            f"(95% range {low * 100:+.1f} to {high * 100:+.1f} percentage points).",
            "",
        ]
    return "\n".join(lines)


# ----------------------------------------------------------------- 4. command line


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pakkadekha", description="Is the AI guessing about this photo?")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build", help="train the mini model and the guard")
    p.add_argument("--quick", action="store_true", help="5 times less data, for a fast check")
    p.add_argument("--model", choices=["mini", "smolvlm"], default="mini")
    p.add_argument("--data", type=Path, help="VizWiz-style folder (needed for smolvlm)")
    p.add_argument("--limit", type=int, default=200, help="how many photos to use from --data")
    p = commands.add_parser("evaluate", help="print the results table")
    p.add_argument("--quick", action="store_true")
    p = commands.add_parser("ask", help="ask about one photo")
    p.add_argument("photo", type=Path)
    p.add_argument("question", nargs="?", default="What is this?")
    p.add_argument("--model", choices=["mini", "smolvlm"], default="mini")
    p = commands.add_parser("data", help="save practice photos to a folder")
    p.add_argument("--out", type=Path, default=Path("data/practice"))
    p.add_argument("--n", type=int, default=200)
    p = commands.add_parser("serve", help="start the web app")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "build" and args.model == "smolvlm":
        if not args.data:
            parser.error("--model smolvlm needs --data")
        build_from_folder(SmolVLM(), args.data, args.limit)
    elif args.command == "build":
        build(args.quick)
    elif args.command == "data":
        save_vizwiz(practice_set("practice", args.n), args.out)
        print(f"Saved {args.n} photos in {args.out}")
    elif args.command == "serve":
        import uvicorn

        if not (BUILT / "guard_mini.joblib").exists():
            print("First start: training the small models. This takes one to three minutes.")
            build()
        uvicorn.run("pakkadekha.server:app", port=args.port)
    elif not (BUILT / "guard_mini.joblib").exists():
        raise SystemExit("Nothing is built yet. Run: python -m pakkadekha build")
    elif args.command == "evaluate":
        print(as_markdown(evaluate(args.quick)))
    elif args.command == "ask":
        helper = Assistant(SmolVLM() if args.model == "smolvlm" else None)
        decision = helper.ask(vision.load_photo(args.photo.read_bytes()), args.question)
        print(f"{decision.outcome.upper()}: {decision.message}")
        if decision.risk is not None:
            print(f'Without the guard the AI would have said "{decision.raw_answer}".')
            print(f"Risk {decision.risk:.2f}, limit {decision.limit:.2f}")
            for name, value in decision.signals.items():
                print(f"  {name:<16}{value:.2f}")
