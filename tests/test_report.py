import numpy as np
import pytest

from contribution.cookbooks.fiqa_hybrid.fiqa_hybrid import ndcg
from ranking import metrics, rank
from report import contrast


def test_constant_effect():
    result = contrast(np.ones(12) * 0.25)
    assert result == dict(delta=0.25, low=0.25, high=0.25, wins=12, ties=0, losses=0)


@pytest.mark.parametrize("cutoff", [0, 0.25, 0.9])
def test_cookbook_parity(cutoff):
    scores = [0.5, 0.2, 0.1, 0.8, 0.7]
    gold = {0, 1, 3, 7}
    row = {"hits": [0, 1, 3], "positives": len(gold)}
    ids = rank(list(range(5)), scores, cutoff)
    assert ndcg(row, scores, cutoff) == pytest.approx(metrics(ids, gold)[0])
