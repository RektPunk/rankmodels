import numpy as np
from typing import Self
from dataclasses import dataclass
from collections.abc import Sequence
from .babington_smith import BabingtonSmith
from .utils import ranking_rows


NEUTRAL_PROBABILITY = 0.25
MIN_ITEMS = 5


class BradleyTerryMallows(BabingtonSmith):
    def fit(self, rankings: Sequence[Sequence[str]]) -> Self:
        """Estimate each pairwise probability from complete rankings."""
        rows = ranking_rows(rankings)
        result = bradley_terry_mallows_fit(rows)

        self.items = [str(item) for item in result.items]
        self._index = {item: index for index, item in enumerate(self.items)}
        self.probabilities = {}
        for first in range(len(self.items)):
            for second in range(first + 1, len(self.items)):
                value = float(result.probabilities[first][second])
                self.probabilities[(self.items[first], self.items[second])] = value
                self.probabilities[(self.items[second], self.items[first])] = (
                    1.0 - value
                )
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.items)
        self.n_rankings = int(result.n_rankings)
        self._matrix_signature = None
        self._fitted = True
        return self


@dataclass
class BradleyTerryMallowsFit:
    items: list
    probabilities: list
    n_rankings: int
    log_likelihood: float


def bradley_terry_mallows_fit(rows):
    (items, encoded) = encode_rankings(rows, "Babington Smith")
    m = len(items)
    wins = pairwise_wins(encoded)
    total = len(encoded)

    parameters = [[NEUTRAL_PROBABILITY] * m]
    for first in range(m):
        estimate = sum(wins[first][first + 1:]) + sum(wins[first][:first + 1])/ \
            (np.sum(1 / (np.array(parameters).T + np.array(parameters)) * np.triu(np.ones((m, m)))) * total).item()
        parameters[0][first] = estimate
    probabilities = np.tile(parameters, m).reshape(m,m) / (np.array(parameters).T + np.array(parameters))
    terms = np.log(probabilities)

    return BradleyTerryMallowsFit(
        items=items,
        probabilities=probabilities,
        n_rankings=len(encoded),
        log_likelihood=(terms * (1-np.tril(np.ones((m, m))))).sum().item(),
    )


def encode_rankings(rankings, model):
    if not rankings:
        raise ValueError("rankings is empty")
    first = rankings[0]
    if len(first) < MIN_ITEMS:
        raise ValueError(f"{model} needs at least {MIN_ITEMS} items")

    items = sorted(first)
    if len(set(items)) != len(items):
        raise ValueError("duplicate items")

    encoded = encode_against(rankings, items)
    return items, encoded


def encode_against(rankings, items):
    index = {name: i for i, name in enumerate(items)}
    encoded = []
    for r in rankings:
        if sorted(r) != items:
            raise ValueError("ranking does not match items")
        encoded.append([index[name] for name in r])
        
    return encoded


def pairwise_wins(encoded):
    n_items = len(encoded[0]) if encoded else 0
    wins = [[0] * n_items for _ in range(n_items)]
    for ranking in encoded:
        for position, first in enumerate(ranking):
            for second in ranking[position + 1:]:
                wins[first][second] += 1
    return wins


if __name__ == '__main__':
    item_names = [f"{item:02d}" for item in range(5)]
    rankings = np.array([
        [2, 0, 1, 3, 4],
        [0, 1, 4, 3, 2],
        [0, 1, 3, 4, 2],
        [2, 1, 0, 4, 3],
        [0, 2, 1, 4, 3],
        [3, 1, 2, 4, 0],
        [1, 0, 3, 2, 4],
        [1, 0, 2, 3, 4],
        [2, 1, 0, 3, 4],
        [2, 1, 0, 4, 3]],
        )

    model = BradleyTerryMallows().fit([[item_names[item] for item in ranking] for ranking in rankings])
    print(model.probabilities)
