<div style="text-align: center;">
  <img src="https://capsule-render.vercel.app/api?type=transparent&height=300&color=gradient&text=rankmodels&section=header&reversal=false&height=120&fontSize=90&fontColor=ff5500">
</div>

Probabilistic ranking models and statistical methods.

```bash
pip install rankmodels
```

## Model overview

| Model               | Input data                     | Statistical model              | Samples full rankings |
| ------------------- | ------------------------------ | ------------------------------ | :-------------------: |
| BradleyTerry        | Pairwise comparisons           | Logistic                       |           ✓           |
| Thurstone           | Pairwise comparisons           | Probit                         |           ✓           |
| Davidson            | Pairwise comparisons with ties | Logistic with tie parameter    |           —           |
| RaoKupper           | Pairwise comparisons with ties | Threshold-based                |           —           |
| PlackettLuce        | Complete or partial rankings   | Sequential choice              |           ✓           |
| Mallows             | Complete rankings              | Kendall distance               |           ✓           |
| GeneralizedMallows  | Complete rankings              | Stage-wise Kendall distance    |           ✓           |
| BabingtonSmith      | Complete rankings              | Pairwise product               |           ✓           |
| MallowsBradleyTerry | Complete rankings              | Bradley-Terry pairwise product |           ✓           |

A dash means the feature does not apply or is not supported. Models marked ✓ can sample complete rankings from their fitted distributions.

## Choosing a model

- **Binary pairwise comparisons:** Use `BradleyTerry` for a logistic model or `Thurstone` for a probit model.
- **Pairwise comparisons with ties:** Use `Davidson` or `RaoKupper`, depending on the tie model.
- **Complete or partial rankings:** Use `PlackettLuce` for a sequential choice model.
- **Complete rankings with a common dispersion parameter:** Use `Mallows`.
- **Complete rankings with stage-specific dispersion:** Use `GeneralizedMallows`.
- **Complete rankings modeled through pairwise products:** Use `BabingtonSmith`.
- **Complete rankings with Bradley-Terry pairwise structure:** Use `MallowsBradleyTerry`.

## Models

### BradleyTerry

Use `BradleyTerry` for pairwise comparison data. Each comparison is `(first, second)`; `y=1` means the first item wins, `y=0` means the second item wins, and values between 0 and 1 are allowed.

```python
from rankmodels import BradleyTerry

comparisons = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
]
# Proportion of wins for the first player (between 0 and 1).
y = [0.75, 0.60, 0.40]
# Number of observations for each comparison.
weights = [20, 15, 10]

model = BradleyTerry().fit(comparisons, y, weights)

print(model.coefficients)  # {'player:A': ..., 'player:B': ...}
print(model.abilities)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.ability_se)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.log_likelihood)
print(model.converged)

print(model.predict([("A", "B"), ("B", "C")]))
print(model.log_prob(comparisons, y, weights))
print(model.score(comparisons, y, weights))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `coefficients`: estimated coefficients keyed by `"player:<name>"`. The baseline player is omitted.
- `abilities`: estimated ability for every player. The baseline player is `0.0`.
- `ability_se`: standard error for every player. The baseline player is `0.0`.
- `log_likelihood`: fitted log likelihood.
- `converged`: whether the fitting algorithm converged.
- `n_items`: number of players.
- `n_rankings`: number of comparison rows.

Methods:

- `fit(comparisons, y, weights=None)`: estimate abilities. `y` is required. `weights` optionally gives each comparison a different influence.
- `predict(comparisons)`: return the fitted probability that the first player wins.
- `log_prob(comparisons, y, weights=None)`: return each comparison's weighted Bernoulli log probability.
- `score(comparisons, y, weights=None)`: return the mean fitted log probability.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the fitted Bradley-Terry distribution.

`tol` and `max_iter` are keyword-only constructor options.

### Thurstone

Use `Thurstone` for pairwise comparison data when a probit link is preferred. Each comparison is `(first, second)`; `y=1` means the first item wins, `y=0` means the second item wins, and values between 0 and 1 are allowed. Probabilities follow a standard normal link on the difference between the two abilities.

```python
from rankmodels import Thurstone

comparisons = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
]
# Proportion of wins for the first player (between 0 and 1).
y = [0.75, 0.60, 0.40]
# Number of observations for each comparison.
weights = [20, 15, 10]

model = Thurstone().fit(comparisons, y, weights)

print(model.coefficients)  # {'player:A': ..., 'player:B': ...}
print(model.abilities)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.ability_se)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.log_likelihood)
print(model.converged)

print(model.predict([("A", "B"), ("B", "C")]))
print(model.log_prob(comparisons, y))
print(model.score(comparisons, y))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `coefficients`: estimated coefficients keyed by `"player:<name>"`. The baseline player is omitted.
- `abilities`: estimated ability for every player. The baseline player is `0.0`.
- `ability_se`: standard error for every player. The baseline player is `0.0`.
- `log_likelihood`: fitted log likelihood.
- `converged`: whether the fitting algorithm converged.
- `n_items`: number of players.
- `n_rankings`: number of comparison rows.

Methods:

- `fit(comparisons, y, weights=None)`: estimate abilities. `y` is required. `weights` optionally gives each comparison a different influence.
- `predict(comparisons)`: return the fitted probability that the first player wins.
- `log_prob(comparisons, y, weights=None)`: return each comparison's weighted Bernoulli log probability.
- `score(comparisons, y, weights=None)`: return the mean fitted log probability.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the fitted Thurstone distribution.

`tol` and `max_iter` are keyword-only constructor options.

### Davidson

Use `Davidson` for pairwise comparison data that includes ties. `outcome=1` means the first player wins, `outcome=0` means a tie, and `outcome=-1` means the second player wins. `weights` counts how often each outcome was observed, so aggregated counts stay compact.

```python
from rankmodels import Davidson

comparisons = [
    ("A", "B"),
    ("A", "B"),
    ("A", "B"),
    ("A", "C"),
    ("A", "C"),
    ("A", "C"),
    ("B", "C"),
    ("B", "C"),
    ("B", "C"),
]
outcome = [1, 0, -1] * 3
weights = [40, 12, 8, 25, 6, 4, 15, 5, 6]

model = Davidson().fit(comparisons, outcome, weights)

print(model.coefficients)  # {'player:A': ..., 'player:B': ...}
print(model.abilities)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.ability_se)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.tie_parameter)  # nu > 0
print(model.tie_parameter_se)
print(model.log_likelihood)
print(model.converged)
print(model.n_items)
print(model.n_rankings)

print(model.predict([("A", "B"), ("B", "C")]))  # columns: first, tie, second
print(model.log_prob(comparisons, outcome, weights))
print(model.score(comparisons, outcome, weights))
```

Fitted attributes:

- `coefficients`: estimated coefficients keyed by `"player:<name>"`. The baseline player is omitted.
- `abilities`: estimated ability for every player. The baseline player is `0.0`.
- `ability_se`: standard error for every player. The baseline player is `0.0`.
- `tie_parameter`: estimated tie parameter `nu > 0`. Smaller values mean fewer ties; `nu` near `0` approaches Bradley-Terry.
- `tie_parameter_se`: standard error of `nu`.
- `log_likelihood`: fitted log likelihood.
- `converged`: whether the fitting algorithm converged.
- `n_items`: number of players.
- `n_rankings`: number of comparison rows.

Methods:

- `fit(comparisons, outcome, weights=None)`: estimate abilities and `nu`. `outcome` must be `1`, `0`, or `-1`. `weights` optionally counts repeated outcomes.
- `predict(comparisons)`: return an `(n, 3)` array with the fitted probabilities of first win, tie, and second win.
- `log_prob(comparisons, outcome, weights=None)`: return each comparison's weighted log probability.
- `score(comparisons, outcome, weights=None)`: return the mean fitted log probability.

`tol` and `max_iter` are keyword-only constructor options. `Davidson` does not provide `sample`.

### RaoKupper

Use `RaoKupper` for pairwise comparison data with ties. It uses the same data shape as `Davidson`: `outcome=1` means the first player wins, `outcome=0` means a tie, and `outcome=-1` means the second player wins. `weights` counts how often each outcome was observed.

```python
from rankmodels import RaoKupper

comparisons = [
    ("A", "B"),
    ("A", "B"),
    ("A", "B"),
    ("A", "C"),
    ("A", "C"),
    ("A", "C"),
    ("B", "C"),
    ("B", "C"),
    ("B", "C"),
]
outcome = [1, 0, -1] * 3
weights = [40, 12, 8, 25, 6, 4, 15, 5, 6]

model = RaoKupper().fit(comparisons, outcome, weights)

print(model.coefficients)  # {'player:A': ..., 'player:B': ...}
print(model.abilities)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.ability_se)  # {'A': ..., 'B': ..., 'C': 0.0}
print(model.tie_parameter)  # theta >= 1
print(model.tie_parameter_se)
print(model.log_likelihood)
print(model.converged)
print(model.n_items)
print(model.n_rankings)

print(model.predict([("A", "B"), ("B", "C")]))  # columns: first, tie, second
print(model.log_prob(comparisons, outcome, weights))
print(model.score(comparisons, outcome, weights))
```

Fitted attributes:

- `coefficients`: estimated coefficients keyed by `"player:<name>"`. The baseline player is omitted.
- `abilities`: estimated ability for every player. The baseline player is `0.0`.
- `ability_se`: standard error for every player. The baseline player is `0.0`.
- `tie_parameter`: estimated tie parameter `theta >= 1`. `theta=1` means no ties; larger values mean more ties.
- `tie_parameter_se`: standard error of `theta`.
- `log_likelihood`: fitted log likelihood.
- `converged`: whether the fitting algorithm converged.
- `n_items`: number of players.
- `n_rankings`: number of comparison rows.

Methods:

- `fit(comparisons, outcome, weights=None)`: estimate abilities and `theta`. `outcome` must be `1`, `0`, or `-1`. `weights` optionally counts repeated outcomes.
- `predict(comparisons)`: return an `(n, 3)` array with the fitted probabilities of first win, tie, and second win.
- `log_prob(comparisons, outcome, weights=None)`: return each comparison's weighted log probability.
- `score(comparisons, outcome, weights=None)`: return the mean fitted log probability.

`tol` and `max_iter` are keyword-only constructor options. `RaoKupper` does not provide `sample`.

### PlackettLuce

Use `PlackettLuce` when observations are complete rankings or top-k partial rankings. Partial rankings may contain different subsets of the same item universe; the universe is the union of all items.

```python
from rankmodels import PlackettLuce

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
    ["coffee", "juice", "tea"],
    ["juice", "tea", "coffee"],
    ["tea", "coffee"],
    ["coffee", "tea"],
    ["tea"],
    ["juice"],
]

model = PlackettLuce(tol=1e-10, max_iter=100).fit(rankings)

print(model.coefficients)  # {'item:coffee': ..., 'item:juice': ...}
print(model.abilities)  # {'coffee': ..., 'juice': ..., 'tea': 0.0}
print(model.ability_se)  # {'coffee': ..., 'juice': ..., 'tea': 0.0}
print(model.items)  # ['coffee', 'juice', 'tea']
print(model.log_likelihood)
print(model.converged)

print(model.predict([("tea", "coffee"), ("coffee", "juice")]))
print(model.log_prob(rankings))
print(model.score(rankings))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `coefficients`: estimated coefficients keyed by `"item:<name>"`. The baseline item is omitted.
- `abilities`: estimated ability for every item. The baseline item is `0.0`.
- `ability_se`: standard error for every item. The baseline item is `0.0`.
- `items`: all item names used by the model. The baseline item is last.
- `log_likelihood`: fitted log likelihood.
- `converged`: whether the fitting algorithm converged.
- `n_items`: number of items.
- `n_rankings`: number of input rankings.

Methods:

- `fit(rankings)`: estimate item abilities from complete or partial rankings.
- `predict(comparisons)`: return the probability that the first item beats the second.
- `log_prob(rankings)`: return the log probability of each ranking, including partial top-k rankings.
- `score(rankings)`: return the mean log probability of the rankings.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the fitted Plackett-Luce distribution.

`tol` and `max_iter` are keyword-only constructor options.

### Mallows

`Mallows` estimates a central ranking and a dispersion parameter `phi` from complete rankings.

```python
from rankmodels import Mallows

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
    ["coffee", "juice", "tea"],
    ["juice", "tea", "coffee"],
]

model = Mallows().fit(rankings)

print(model.center)  # central ranking
print(model.phi)  # dispersion
print(model.distance)  # total Kendall distance from the center
print(model.log_likelihood)
print(model.n_items)
print(model.n_rankings)

print(model.log_prob(rankings))
print(model.score(rankings))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `center`: estimated central ranking.
- `phi`: dispersion in `[0, 1]` (`0` = center, `1` = uniform).
- `distance`: total Kendall distance between the fitted center and the input rankings.
- `log_likelihood`: fitted log likelihood.
- `n_items`: number of items.
- `n_rankings`: number of input rankings.

Methods:

- `fit(rankings)`: estimate the center and `phi`.
- `log_prob(rankings)`: return the log probability of each ranking.
- `score(rankings)`: return the mean log probability of the rankings.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the fitted Mallows distribution.

### GeneralizedMallows

`GeneralizedMallows` extends the Kendall distance Mallows model with one dispersion parameter per insertion stage. `phi[j]` controls the number of later-center items that move ahead of the item at center position `j`; the final item has no parameter. Each parameter is in `[0, 1]`, where `0` fixes that stage and `1` makes its insertion position uniform.

```python
from rankmodels import GeneralizedMallows

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
    ["coffee", "juice", "tea"],
    ["juice", "tea", "coffee"],
]

model = GeneralizedMallows().fit(rankings)

print(model.center)
print(model.phi)  # stage-specific dispersion values
print(model.n_items)
print(model.n_rankings)
print(model.log_prob(rankings))
print(model.sample(3, seed=7))
```

The fit starts from the same Kemeny consensus center as `Mallows` and then refines that center by hill climbing over insertion moves. Each candidate center re-estimates the stage parameters from its empirical inversion counts, so the search maximizes the profile log-likelihood and never accepts a move that lowers it. The returned stage parameters are conditional MLEs for the refined center.

Fitted attributes:

- `center`: estimated central ranking.
- `phi`: stage-specific dispersion values in `[0, 1]`.
- `log_likelihood`: fitted log likelihood.
- `n_items`: number of items.
- `n_rankings`: number of input rankings.

Methods:

- `fit(rankings)`: estimate the center and stage parameters from complete rankings.
- `log_prob(rankings)`: return each ranking's log probability.
- `score(rankings)`: return mean log probability.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the fitted distribution.

### BabingtonSmith

`BabingtonSmith` estimates a separate pairwise win probability for every item pair from complete rankings.

```python
from rankmodels import BabingtonSmith

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
    ["coffee", "juice", "tea"],
    ["juice", "tea", "coffee"],
]

model = BabingtonSmith().fit(rankings)

print(model.items)  # item order used by probabilities
print(model.probabilities)  # {('coffee', 'juice'): ..., ('juice', 'coffee'): ..., ...}
print(model.probabilities[("juice", "coffee")])
print(model.n_items)
print(model.n_rankings)
print(model.log_likelihood)

print(model.predict([("tea", "coffee"), ("coffee", "juice")]))
print(model.log_prob(rankings))
print(model.score(rankings))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `items`: item names in the order used by `probabilities`.
- `probabilities`: estimated pairwise win probabilities keyed by ordered pairs. Both `("coffee", "juice")` and `("juice", "coffee")` are present, with `p(b, a) = 1 - p(a, b)`. Self-pairs are omitted.
- `n_items`: number of items.
- `n_rankings`: number of input rankings.
- `log_likelihood`: sum of the unnormalized pairwise log weights.

Methods:

- `fit(rankings)`: estimate each pairwise win probability.
- `predict(comparisons)`: return the fitted probability that the first item beats the second.
- `log_prob(rankings)`: return each ranking's **unnormalized** pairwise log weight.
- `score(rankings)`: return the mean unnormalized pairwise log weight.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the normalized product distribution.

### Babington-Smith semantics

`probabilities[(a, b)]` is the direct pairwise win probability, while `sample` draws from the normalized product of those probabilities. Sampled pairwise frequencies therefore need not equal `probabilities`. `log_prob` and `score` are **unnormalized**.

### MallowsBradleyTerry

`MallowsBradleyTerry` models complete rankings as a normalized product of Bradley-Terry pairwise probabilities. It estimates one positive ability per item from the pairwise wins implied by the rankings and sets `p(a, b) = ability[a] / (ability[a] + ability[b])`.

```python
from rankmodels import MallowsBradleyTerry

rankings = [
    ["tea", "coffee", "juice"],
    ["tea", "juice", "coffee"],
    ["coffee", "tea", "juice"],
    ["coffee", "juice", "tea"],
    ["juice", "tea", "coffee"],
]

model = MallowsBradleyTerry().fit(rankings)

print(model.items)  # item order used by abilities and probabilities
print(model.abilities)  # positive abilities that sum to one
print(model.probabilities)  # {('coffee', 'juice'): ..., ('juice', 'coffee'): ..., ...}
print(model.n_items)
print(model.n_rankings)
print(model.log_likelihood)

print(model.predict([("tea", "coffee"), ("coffee", "juice")]))
print(model.log_prob(rankings))
print(model.score(rankings))
print(model.sample(3, seed=7))
```

Fitted attributes:

- `items`: item names in the order used by `abilities` and `probabilities`.
- `abilities`: positive relative abilities, normalized to sum to one.
- `probabilities`: estimated pairwise probabilities keyed by ordered pairs. Both `("coffee", "juice")` and `("juice", "coffee")` are present, with `p(b, a) = 1 - p(a, b)`. Self-pairs are omitted.
- `n_items`: number of items.
- `n_rankings`: number of input rankings.
- `log_likelihood`: sum of the unnormalized pairwise log weights.

Methods:

- `fit(rankings)`: estimate item abilities from complete rankings. Each item's ability is its share of pairwise wins, smoothed with half a pseudo-win so that no pair becomes degenerate.
- `predict(comparisons)`: return the fitted probability that the first item beats the second.
- `log_prob(rankings)`: return each ranking's **unnormalized** pairwise log weight.
- `score(rankings)`: return the mean unnormalized pairwise log weight.
- `sample(n_samples=1, *, seed=42)`: draw complete rankings from the normalized product distribution.

### Mallows-Bradley-Terry semantics

`probabilities[(a, b)]` is the Bradley-Terry pairwise probability derived from the fitted abilities, while `sample` draws from the normalized product of those probabilities, which is the Mallows-Bradley-Terry ranking distribution. Sampled pairwise frequencies therefore need not equal `probabilities`. `log_prob` and `score` are **unnormalized**.
