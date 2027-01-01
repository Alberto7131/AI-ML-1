# Contributing to PakkaDekha

First time in open source? Start with an issue labelled `good first issue`. Questions are welcome in the issue itself.

## 1. Take an issue

1. Open the [free PakkaDekha issues](https://github.com/gdg-oc-igdtuw/AI-ML-1/issues?q=is%3Aissue+is%3Aopen+label%3APakkaDekha+no%3Aassignee). Issues without that label belong to other projects in this repository.
2. Comment `/assign` on a free issue. The bot assigns it to you.
3. You can hold **2 issues at a time**. An issue counts until its pull request is merged.
4. Can't continue? Comment `/unassign` so that someone else can take it.

| Label | Points when merged |
|---|---|
| `easy` | 2 |
| `medium` | 5 |
| `hard` | 10 |

Pull requests closed without merging get no points, and nothing is taken away. Points are in the `scores/` folder.

## 2. Set up

Follow [Run it](README.md#run-it) in the README. Then connect your copy to the original and make a branch:

```
git remote add upstream https://github.com/gdg-oc-igdtuw/AI-ML-1.git
git fetch upstream
git switch -c pakkadekha/12-glare-tip upstream/main
```

Use your issue's number instead of 12.

## 3. Make the change

- Change files only inside `PakkaDekha/`. Other folders, such as `DocumentMind/`, and the files at the top of the repository belong to other people.
- Add files by name, for example `git add PakkaDekha/pakkadekha/vision.py`. Avoid `git add .`
- Keep it small, and only do what the issue asks.
- Put code in the file where it belongs. A new file needs a good reason.
- Add a test for anything that behaves differently.
- New large packages go in a separate `requirements-*.txt`. The basic install must stay light.
- Never commit datasets, trained models, `.venv`, `node_modules` or personal photos.

**Adding a doubt signal?** Write one function in `signals.py` with `@signal("name", "why it worries us")` above it, and add a readable name to `SIGNAL_NAMES` in `frontend/src/Results.jsx`. Then run `build` again. A signal may use the photo, the question and the AI's reply. It must never use the true answer or the kind of damage.

**Changing how the guard decides?** Run `python -m pakkadekha evaluate` before and after, and paste both tables in your pull request. Keep the seeds and test sizes as they are. An honest "this did not help" can be merged too.

**Changing the page?** Try it with only the keyboard. Every control needs a visible label. Add screenshots at phone and laptop width.

**Did you fix something in "Known weak spots" in `docs/DESIGN.md`?** Update that list too. The maintainer updates `docs/RESULTS.md` and the README numbers.

## 4. Check it

```
python -m ruff check .
python -m pytest
```

If you changed the page, also run:

```
cd frontend
npm run build
```

## 5. Open a pull request

1. Push your branch to your fork and open a pull request to `gdg-oc-igdtuw/AI-ML-1`, branch `main`.
2. Start the title with `[PakkaDekha]`.
3. Write `Closes #12` in the description, with your issue's number. The bot needs this to give you points.
4. Say what you changed, how you tested it, and what you tried that didn't work.
5. If you used an AI assistant, say so. You should be able to explain every line.

Open it early as a draft if you want feedback. Only the person assigned to an issue should open a pull request for it.

To bring in newer changes from the original:

```
git fetch upstream
git merge upstream/main
```

Be kind, and assume people mean well. Report unkind behaviour to a maintainer.
