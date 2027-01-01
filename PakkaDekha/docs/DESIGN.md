# PakkaDekha: plan and design

**The one question:** when AI describes a photo to a blind person, how do we know it isn't making things up?

A blind user cannot double-check the answer, so a confident wrong answer is worse than no answer.
PakkaDekha sits between the vision model and the user and picks one of three outcomes:
**answer**, **retake** (with a tip that says what to fix) or **refuse** ("I'm not sure").

## What the baseline is, and is not

It is small, runs on a laptop CPU with no downloads, no GPU and no API key, and is honest about its limits.

| Part | Baseline | Room to grow |
|---|---|---|
| Photos | Drawn shop products, made by code, right answer known | VizWiz: real photos by blind users |
| Model that answers | `mini`: three small neural networks. It always answers, even when it can't know | `smolvlm`: optional real vision-language model |
| Doubt signals | blur, darkness, confidence, self-consistency, object check, novelty | OCR agreement, hidden-state probe, detector |
| Decision | logistic regression and one threshold, tuned on a validation split | temperature scaling, conformal threshold |
| Proof | fused guard vs always-answer and single-signal guards on held-out photos | real-photo leaderboard, misleading-text test |

## Flow

```
photo + question
      |
 [1] risky question?    guard.py    medicines, money and so on: refuse at once
 [2] model answers      guard.py    mini or smolvlm, same interface
 [3] doubt signals      signals.py  each signal: 0 = fine, 1 = worrying
 [4] risk score         guard.py    chance that the answer is wrong
 [5] decision           guard.py    answer / retake / refuse
      |
 FastAPI + SQLite       server.py   stores the decision, never the photo
      |
 React page                         spoken, keyboard-friendly
```

## Files: few and full

| File | Holds |
|---|---|
| `pakkadekha/vision.py` | image loading, drawing practice photos, damaging them, quality checks, features |
| `pakkadekha/signals.py` | the doubt signals |
| `pakkadekha/guard.py` | the models that answer, the decision |
| `pakkadekha/lab.py` | datasets, training, evaluation, command line |
| `pakkadekha/server.py` | web API and decision log |
| `frontend/src/` | `App.jsx` for asking, `Results.jsx` for answers and results |
| `tests/` | one test file per area |

## Design choices and why

- **Strategy pattern** for models: anything with a `name` and the methods `answer`, `objects_seen` and `unfamiliar` can be guarded.
- **Registry pattern** for signals: a new signal is one decorated function. Training picks it up.
- **Trained files are not committed.** They are built on your machine in one to three minutes, so two pull requests never conflict over a binary file.
- **Synthetic data uses the VizWiz annotation format**, so the same loader reads both.
- **Separate splits** for training the answering model, fitting the guard, choosing the limit, and testing. Never tune on test.
- **Three test sets**: clear photos, damage the guard was trained on (blur, dark), and damage it never saw (glare, cropped, noise). Without the third, the guard would only be proving that it can spot the blur we added.
- **Every result sits next to simpler ideas**: random, photo quality only, AI confidence only, and an impossible perfect guard.
- **A new photo is asked for only when a new photo can help**, and at most twice. After that it suggests another way.
- **The log has no photo, question or answer**, because a blind user may not know that a letter or a face is in the picture.

## Known weak spots

These are real, and each one has an issue.

- Strong glare is mistaken for blur, so the tip is wrong.
- The guard refuses nearly everything when the damage is of a new kind.
- About a quarter of questions about missing labels still get an invented word on clear photos.
- The list of risky questions is short and English only.
- SmolVLM has no trained guard, no object check and no novelty check.

## Safety limits

Not for medicines, money, allergies, crossing roads or anything where a mistake can hurt someone.
Results on drawn photos say nothing about real photos until someone runs the real-photo test.
