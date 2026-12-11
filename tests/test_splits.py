import pandas as pd
import pytest

from stw import splits as S


def synthetic(n_ids_per_class=50, photos=3):
    rows = []
    for c in range(1, 11):
        for k in range(n_ids_per_class):
            tok = f"c{c}_id{k}"
            for j in range(photos + (k % 3)):          # uneven photo counts
                rows.append({"paths": f"{tok}/{j}.jpg", "tokens": tok, "new_tokens": tok, "class": c,
                             "dataset": "synthetic", "number_of_photos": photos + (k % 3)})
    return pd.DataFrame(rows)


def test_individual_splits_are_identity_disjoint_and_complete():
    df = synthetic()
    sp = S.make_individual_splits(df, seed=42)
    for a, b in [("train", "test"), ("holdout_train", "holdout_val"), ("holdout_val", "test"),
                 ("train", "custom_test"), ("test", "custom_test"), ("holdout_train", "test")]:
        S.assert_identity_disjoint(sp[a], sp[b], a, b)
    assert set(sp["holdout_train"].new_tokens) | set(sp["holdout_val"].new_tokens) == set(sp["train"].new_tokens)
    total = len(sp["train"]) + len(sp["test"]) + len(sp["custom_test"])
    assert total == len(df)
    for k in range(1, 6):
        S.assert_identity_disjoint(sp[f"cv_train_fold{k}"], sp[f"cv_val_fold{k}"])


def test_custom_test_has_ten_ids_per_class():
    df = synthetic()
    sp = S.make_individual_splits(df)
    per_class = sp["custom_test"].drop_duplicates("new_tokens").groupby("class").size()
    assert (per_class == 10).all() and len(per_class) == 10


def test_splits_are_stratified_by_identity_class():
    df = synthetic()
    sp = S.make_individual_splits(df)
    ids = sp["test"].drop_duplicates("new_tokens").groupby("class").size()
    assert ids.min() >= 7 and ids.max() <= 9      # 40 non-custom ids/class * 0.2 = 8


def test_image_split_leaks_identities_as_expected():
    df = synthetic()
    sp = S.make_image_splits(df)
    with pytest.raises(AssertionError):
        S.assert_identity_disjoint(sp["train"], sp["test"])   # STD protocol is the leaky diagnostic


def test_inconsistent_identity_label_is_rejected(tmp_path):
    df = synthetic(n_ids_per_class=2)
    df.loc[0, "class"] = 7
    p = tmp_path / "a.csv"; df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        S.load_annotations(str(p))
