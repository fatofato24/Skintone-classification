import numpy as np
import pytest

from stw import metrics as M


def test_confusion_and_basic_metrics():
    y = np.array([0, 0, 1, 1, 2, 9])
    p = np.array([0, 1, 1, 3, 2, 8])
    assert M.confusion_matrix(y, p).sum() == 6
    assert M.accuracy(y, p) == pytest.approx(3 / 6)            # exact hits: 0,1(idx2),2
    assert M.off_by_one_accuracy(y, p) == pytest.approx(5 / 6)  # all but |1-3|=2
    assert M.mean_absolute_error(y, p) == pytest.approx((0 + 1 + 0 + 2 + 0 + 1) / 6)


def test_balanced_accuracy_is_mean_per_class_recall():
    # class 0: 1/2 right, class 1: 1/2 right, class 2: 1/1 right -> (0.5+0.5+1)/3
    y = np.array([0, 0, 1, 1, 2]); p = np.array([0, 5, 1, 7, 2])
    assert M.balanced_accuracy(y, p) == pytest.approx(2 / 3)


def test_weighted_ooacc_matches_paper_formula():
    y = np.array([0] * 8 + [5] * 2)
    p = np.array([0] * 4 + [3] * 4 + [5, 9])
    # class 0: 4/8 within one; class 5: 1/2 within one
    oo = {0: 4 / 8, 5: 1 / 2}
    n = {0: 8, 5: 2}; N = 10; C = 2
    w = {c: N / (C * n[c]) for c in n}
    expected = sum(w[c] * oo[c] for c in n) / sum(w.values())
    assert M.weighted_off_by_one_accuracy(y, p) == pytest.approx(expected)


def test_weighted_ooacc_variants_on_imbalanced_toy():
    y = np.array([0] * 90 + [9] * 10)
    p = np.array([0] * 90 + [0] * 10)   # perfect on the big class, wrong on the small one
    assert M.off_by_one_accuracy(y, p) == pytest.approx(0.9)
    # macro: both classes count equally -> 0.5
    assert M.weighted_off_by_one_accuracy(y, p, mode="macro") == pytest.approx(0.5)
    # literal Eq.(1): w0=100/(2*90), w9=100/(2*10) -> rare class counts 9x -> 0.1
    assert M.weighted_off_by_one_accuracy(y, p, mode="paper") == pytest.approx(0.1)


def test_reproduces_numbers_from_paper_figure6_confusion_matrix():
    """STW-test confusion matrix of SkinToneNet printed in the paper (Fig. 6, left)."""
    cm = np.array([
        [20, 203, 18, 1, 0, 0, 0, 0, 0, 0], [16, 828, 247, 9, 0, 0, 1, 0, 0, 0],
        [8, 350, 606, 140, 13, 0, 0, 0, 0, 0], [0, 41, 129, 183, 27, 2, 0, 0, 0, 0],
        [0, 21, 63, 171, 73, 28, 2, 0, 0, 0], [0, 0, 0, 12, 21, 81, 82, 22, 0, 0],
        [0, 1, 1, 1, 0, 22, 358, 237, 33, 7], [0, 0, 1, 0, 0, 3, 238, 540, 103, 14],
        [0, 0, 0, 0, 0, 0, 60, 167, 305, 37], [0, 0, 0, 0, 0, 0, 7, 44, 118, 40]])
    y, p = [], []
    for i in range(10):
        for j in range(10):
            y += [i] * cm[i, j]; p += [j] * cm[i, j]
    s = M.summarize(y, p)
    assert s["n"] == 5755
    assert s["bacc"] == pytest.approx(0.430, abs=5e-4)          # paper Table 1 reports 0.43
    assert s["wooacc"] == pytest.approx(0.860, abs=5e-4)        # literal Eq.(1); Table 1 prints 0.87
    assert s["wooacc_macro"] == pytest.approx(0.895, abs=5e-4)  # macro variant


def test_absent_classes_are_ignored():
    y = np.array([2, 2, 3]); p = np.array([2, 2, 3])
    s = M.summarize(y, p)
    assert s["bacc"] == pytest.approx(1.0) and s["wooacc"] == pytest.approx(1.0)
    assert s["per_class_recall"][0] is None and s["per_class_recall"][2] == 1.0
