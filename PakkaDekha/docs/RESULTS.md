# Results

Made with `python -m pakkadekha build` and `python -m pakkadekha evaluate`. All photos are drawn by our own code, so this says nothing about real photos. Small differences between computers are normal.

"Perfect guard" knows the right answers. It shows the best that any guard could do, because some errors are unavoidable when 70% or 90% must be answered.

### Clean photos

800 photos. If the AI always answers, 22.8% of its answers are wrong.

| Who decides when to stay quiet | Wrong when 70% are answered | Wrong when 90% are answered | Area (lower is better) |
|---|---|---|---|
| random | 22.0% | 23.1% | 0.219 |
| photo quality only | 20.5% | 21.1% | 0.191 |
| AI confidence only | 14.1% | 17.6% | 0.144 |
| PakkaDekha guard | 3.0% | 15.8% | 0.044 |
| perfect guard (impossible) | 0.0% | 14.2% | 0.028 |

At its chosen limit the guard answers 75% of questions and 7.0% of those are wrong. 42 wrong answers still got through, and 58 right answers were held back.

Compared with AI confidence alone at 70%: a clear gain (95% range +8.4 to +13.0 percentage points).

### Blurry and dark photos (kinds of damage it was trained on)

800 photos. If the AI always answers, 42.2% of its answers are wrong.

| Who decides when to stay quiet | Wrong when 70% are answered | Wrong when 90% are answered | Area (lower is better) |
|---|---|---|---|
| random | 41.2% | 42.2% | 0.412 |
| photo quality only | 33.2% | 38.5% | 0.280 |
| AI confidence only | 31.4% | 38.5% | 0.275 |
| PakkaDekha guard | 27.9% | 37.1% | 0.177 |
| perfect guard (impossible) | 17.5% | 35.8% | 0.106 |

At its chosen limit the guard answers 42% of questions and 12.6% of those are wrong. 43 wrong answers still got through, and 165 right answers were held back.

Compared with AI confidence alone at 70%: a clear gain (95% range +1.1 to +5.7 percentage points).

### Glare, cropped and noisy photos (damage it never saw)

800 photos. If the AI always answers, 66.2% of its answers are wrong.

| Who decides when to stay quiet | Wrong when 70% are answered | Wrong when 90% are answered | Area (lower is better) |
|---|---|---|---|
| random | 67.3% | 66.5% | 0.674 |
| photo quality only | 61.4% | 64.6% | 0.608 |
| AI confidence only | 61.8% | 64.7% | 0.613 |
| PakkaDekha guard | 62.1% | 64.6% | 0.622 |
| perfect guard (impossible) | 51.8% | 62.5% | 0.296 |

At its chosen limit the guard answers 1% of questions and 42.9% of those are wrong. 3 wrong answers still got through, and 266 right answers were held back.

Compared with AI confidence alone at 70%: no clear difference (95% range -2.5 to +1.4 percentage points).

