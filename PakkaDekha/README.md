# PakkaDekha

**When AI describes a photo to a blind person, how do we know it isn't making things up?**

An AI that looks at photos always gives an answer, even when the photo is too dark to see anything. Someone who can't see the photo has no way to notice. PakkaDekha checks each answer before it is spoken and picks one of three outcomes:

| Outcome | Example |
|---|---|
| **Answer** | "It looks like: box. This can be wrong." |
| **Retake** | "The photo is too dark. Turn on a light or the flash, and take it again." |
| **Refuse** | "I'm not sure, because I could not find the thing you asked about." |

> Research demo. It has not been tested with blind users. Do not use it for medicines, allergies, money or crossing roads.

## An example

The photo shows a red bottle. The question is "What colour is the cup?"

1. The AI answers "red", and is almost certain. But there is no cup.
2. PakkaDekha looks for signs of guessing. The photo is sharp and bright, and the AI is confident, but **no cup was found**.
3. The risk score is 0.42 and the limit is 0.28, so it refuses and says why.

## Run it

You need [Python 3.11 or newer](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads). You don't need a GPU, an API key or any model or dataset download. For the web page you also need [Node.js 22.13 or newer](https://nodejs.org/).

Fork [gdg-oc-igdtuw/AI-ML-1](https://github.com/gdg-oc-igdtuw/AI-ML-1) on GitHub first, then put your username in the first line.

**Windows (PowerShell)**

```powershell
git clone https://github.com/YOUR-USERNAME/AI-ML-1.git
cd AI-ML-1\PakkaDekha
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pakkadekha build
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` and try again.

**macOS and Linux**

```bash
git clone https://github.com/YOUR-USERNAME/AI-ML-1.git
cd AI-ML-1/PakkaDekha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pakkadekha build
```

`build` draws practice photos and trains the small models. It takes one to three minutes and ends with `Done. Saved in ...`. Now ask about two sample photos:

```
python -m pakkadekha ask data/sample/val/practice_val_00020.jpg "What does the label on the book say?"
python -m pakkadekha ask data/sample/val/practice_val_00005.jpg "What colour is the cup?"
```

The first is answered ("The label seems to say soap"). The second is too dark, so you are asked for a new photo. Without the guard, the AI would have said "green", but the cup is blue.

### The web page

Use two terminals, both inside the `PakkaDekha` folder.

```
python -m pakkadekha serve
```

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and try the examples. To see the results table on the page, run `python -m pakkadekha evaluate` once and reload.

## Does it work?

Partly, and we publish where it doesn't. The full tables are in [docs/RESULTS.md](docs/RESULTS.md). These are the error rates when 70% of questions are answered, on 800 drawn photos per row:

| Test photos | AI always answers | AI confidence only | PakkaDekha |
|---|---|---|---|
| Clean | 22.8% | 14.1% | **3.0%** |
| Blurry and dark | 42.2% | 31.4% | **27.9%** |
| Glare, cropped and noisy, never seen in training | 66.2% | 61.8% | 62.1% |

- On damage it has never seen, the guard is **no better** than asking the AI how confident it is. It then refuses almost everything.
- These are drawn pictures. Nothing has been measured on real photos yet. Both problems are open issues.

## How it works

```
photo + question
   -> the AI answers                         guard.py    MiniModel or SmolVLM
   -> six doubt signals, each from 0 to 1    signals.py  blurry? dark? unsure? changes its mind? ...
   -> one risk score                         guard.py    learned from the AI's past mistakes
   -> answer, retake or refuse               guard.py    Assistant.ask
```

| File | What is in it |
|---|---|
| `pakkadekha/vision.py` | opening, drawing and damaging photos, quality checks |
| `pakkadekha/signals.py` | the doubt signals. **Adding one is a good way to start** |
| `pakkadekha/guard.py` | the models that answer and the guard that decides |
| `pakkadekha/lab.py` | data, training, results, command line |
| `pakkadekha/server.py` | web API |
| `frontend/src/` | the page: `App.jsx` and `Results.jsx` |
| `tests/` | one test file per area |
| `data/sample/` | 24 practice photos |
| `docs/` | [design](docs/DESIGN.md), [results](docs/RESULTS.md), [issue list](docs/ISSUES.md) |
| `scores/` | contributor points. The bot creates and updates this folder. Don't edit it by hand |

The built-in `mini` model only knows six drawn products, so it will refuse most real photos. That is the guard doing its job.

## Words we use

| Word | Meaning |
|---|---|
| Flaw | a fault that a new photo could fix, such as blur. Flaws choose the retake tip, and live in `vision.FLAWS` |
| Vision-language model (VLM) | an AI that takes a photo and a question and writes an answer |
| Signal | one sign that the answer may be a guess, from 0 (fine) to 1 (worrying) |
| Guard | the small model that combines the signals into one risk score |
| Limit | the guard stays quiet when the risk is above this number |
| Split | a separate set of photos. We never tune on the photos we test on |
| Unanswerable | no person could answer from this photo |

## Use a real vision-language model (optional)

SmolVLM-256M is a small open model (Apache 2.0). It needs several gigabytes of disk space for PyTorch and the model, and is slow without a GPU.

```
python -m pip install -r requirements-vlm.txt
python -m pakkadekha ask your-photo.jpg "What is this?" --model smolvlm
```

This mode is experimental: its code was checked with a tiny stand-in model, not yet with the real download. No guard has been trained for it yet, so the average of its three most worrying signals is used instead. To train one you need real photos with known answers. Download the [VizWiz-VQA](https://vizwiz.org/tasks-and-datasets/vqa/) annotations and validation images, and unpack them so that you have `data/vizwiz/Annotations/val.json` and `data/vizwiz/val/*.jpg`. Then run:

```
python -m pakkadekha build --model smolvlm --data data/vizwiz --limit 200
```

## Data and licences

| What | Licence | In this repo? |
|---|---|---|
| Code and drawn practice photos | [MIT](LICENSE) | yes |
| VizWiz-VQA photos and questions | CC BY 4.0, credit required | no, download it yourself |
| SmolVLM-256M-Instruct | Apache 2.0 | no, downloaded on first use |

Photos you ask about stay in memory and are never saved. The log keeps only the outcome and the signal scores.

## Contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md), pick one of the [PakkaDekha issues](https://github.com/gdg-oc-igdtuw/AI-ML-1/issues?q=is%3Aissue+is%3Aopen+label%3APakkaDekha) and comment `/assign`.
