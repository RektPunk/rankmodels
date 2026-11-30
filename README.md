<div style="text-align: center;">
  <img src="https://capsule-render.vercel.app/api?type=transparent&height=300&color=gradient&text=rankmodels&section=header&reversal=false&height=120&fontSize=90&fontColor=ff5500">
</div>

Probabilistic ranking models and statistical methods.

```bash
pip install rankmodels
```

Rankings are ordered lists of item names. Each ranking must contain the same unique items.

## Pairwise comparisons

Use `BradleyTerry` when observations are pairwise outcomes. Each comparison is `(first, second)`; `y=1` means the first item wins, `y=0` means the second wins. Fractional outcomes are allowed.

```python
from rankmodels import BradleyTerry

model = BradleyTerry().fit(
    [("A", "B"), ("A", "C"), ("B", "C")],
    y=[1, 1, 0],
)

print(model.abilities)
print(model.predict([("A", "B"), ("B", "C")]))
print(model.sample(5, seed=7))
```

Optional `weights` can give comparisons different influence. `tol` and `max_iter` configure model fitting.

## Ranking models

```python
from rankmodels import Mallows, PlackettLuce

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
]

mallows = Mallows().fit(rankings)
print(mallows.center, mallows.phi)
print(mallows.log_prob(rankings))
print(mallows.sample(5, seed=7))

pl = PlackettLuce().fit(rankings)
print(pl.abilities)
print(pl.predict([("tea", "coffee")]))
print(pl.score(rankings))
```

`Mallows` estimates a central ranking and dispersion (`phi`). `PlackettLuce` estimates item abilities. Both provide `fit`, `log_prob`, `score`, and `sample`; Plackett–Luce also provides pairwise `predict`.

## Pairwise ranking probabilities

`BabingtonSmith` estimates a separate probability for each item pair from complete rankings.

```python
from rankmodels import BabingtonSmith

model = BabingtonSmith().fit(rankings)
print(model.probabilities)
print(model.log_prob(rankings))
print(model.sample(5, seed=7))
```

For Babington–Smith, `log_prob` returns the unnormalized pairwise log weight; `sample` draws from the corresponding normalized ranking distribution.

`log_prob` returns one value per input row, `score` returns the mean log probability, and `sample(n_samples, seed=42)` returns complete rankings. Samples are reproducible for a fixed seed.
