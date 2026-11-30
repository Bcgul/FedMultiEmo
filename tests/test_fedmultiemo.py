"""Fast checks with synthetic data (FER2013 itself is not part of the repository)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedmultiemo.config import load_config
from fedmultiemo.data import (
    CLASS_INDEX,
    CLASSES,
    client_image_sets,
    client_physio_sets,
    ferplus_majority,
    load_fer,
    load_physio_file,
    partition,
)
from fedmultiemo.fusion import fuse, label_matched_pairs
from fedmultiemo.models import (
    ArrayForest,
    FederatedForest,
    build_cnn,
    build_forest,
    federated_forest_from_arrays,
    forest_proba,
    forest_to_arrays,
    get_named_weights,
    set_named_weights,
)
from fedmultiemo.train import classification_metrics, cnn_centralized, cnn_federated, rf_regimes

ROOT = Path(__file__).resolve().parents[1]
PHYSIO = [ROOT / "data" / "physiological" / f"client_{k}.csv" for k in (1, 2, 3)]


@pytest.fixture(scope="module")
def fer_files(tmp_path_factory):
    """A tiny FER2013-format CSV with FER+ votes."""
    tmp = tmp_path_factory.mktemp("fer")
    rng = np.random.default_rng(0)
    rows, votes = [], []
    for i in range(210):
        usage = ["Training", "PublicTest", "PrivateTest"][i % 3]
        label = i % 7
        pixels = " ".join(map(str, rng.integers(0, 256, 48 * 48)))
        rows.append({"emotion": label, "pixels": pixels, "Usage": usage})
        v = {
            c: 0
            for c in [
                "neutral",
                "happiness",
                "surprise",
                "sadness",
                "anger",
                "disgust",
                "fear",
                "contempt",
                "unknown",
                "NF",
            ]
        }
        name = {0: "anger", 1: "disgust", 2: "fear", 3: "happiness", 4: "sadness", 5: "surprise", 6: "neutral"}[label]
        v[name] = 8
        v["neutral" if name != "neutral" else "anger"] += 2
        votes.append({"Usage": usage, "Image name": f"fer{i:07d}.png", **v})
    pd.DataFrame(rows).to_csv(tmp / "fer2013.csv", index=False)
    pd.DataFrame(votes).to_csv(tmp / "fer2013new.csv", index=False)
    return tmp


@pytest.fixture(scope="module")
def cfg(fer_files):
    return load_config(
        overrides=[
            f"fer.csv={fer_files / 'fer2013.csv'}",
            f"fer.ferplus_csv={fer_files / 'fer2013new.csv'}",
            f"physio.client_files={[str(p) for p in PHYSIO]}",
            "physio.n_estimators=20",
            "centralized.epochs=1",
            "federated.rounds=2",
            "federated.local_epochs=1",
        ]
    )


def test_ferplus_majority_rules():
    cols = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]
    votes = pd.DataFrame(
        [
            [6, 4, 0, 0, 0, 0, 0, 0, 0, 0],  # neutral wins with > 50 %
            [5, 5, 0, 0, 0, 0, 0, 0, 0, 0],  # tie at 50 % -> dropped
            [0, 0, 0, 0, 0, 0, 0, 7, 3, 0],
        ],  # contempt -> dropped
        columns=cols,
    )
    assert ferplus_majority(votes).tolist() == [CLASS_INDEX["neutral"], -1, -1]


def test_load_fer_and_partition(cfg):
    images = load_fer(cfg)
    assert images.x.shape[1:] == (48, 48, 1) and images.x.dtype == np.uint8
    assert {s: len(images.part(s)) for s in ("train", "val", "test")} == {"train": 70, "val": 70, "test": 70}
    clients = client_image_sets(images, cfg, seed=0)
    assert len(clients) == 3 and sum(len(c["train"]) for c in clients) == 70


@pytest.mark.parametrize("scheme", ["iid", "dirichlet"])
def test_partition_covers_every_sample_once(scheme):
    y = np.repeat(np.arange(7), 50)
    owner = partition(y, 5, scheme, 0.5, seed=1)
    assert owner.shape == y.shape and set(np.unique(owner)) <= set(range(5))
    if scheme == "iid":
        assert np.ptp(np.bincount(owner)) <= 7


def test_physio_files_and_labels():
    data = load_physio_file(PHYSIO[0], ["Heart_Rate_(bpm)", "Skin_Conductance"])
    raw = pd.read_csv(PHYSIO[0])
    assert len(data) == len(raw) and data.x.shape[1] == 2
    assert [CLASSES[i] for i in data.y[:3]] == raw["Emotion_Detected"].head(3).tolist()


def test_forest_arrays_match_sklearn(cfg):
    sets = client_physio_sets(cfg, seed=0)
    rf = build_forest(cfg, 0).fit(sets[0]["train"].x, sets[0]["train"].y)
    x = sets[0]["test"].x
    np.testing.assert_allclose(ArrayForest(forest_to_arrays(rf)).predict_proba(x), forest_proba(rf, x), atol=1e-9)


def test_federated_forest_weighting_and_roundtrip(cfg):
    sets = client_physio_sets(cfg, seed=0)
    forests = [build_forest(cfg, k).fit(s["train"].x, s["train"].y) for k, s in enumerate(sets)]
    sizes = [len(s["train"]) for s in sets]
    fed = FederatedForest(forests, sizes)
    x = sets[0]["test"].x
    expected = sum(n / sum(sizes) * forest_proba(f, x) for f, n in zip(forests, sizes, strict=True))
    np.testing.assert_allclose(fed.predict_proba(x), expected)
    arrays = {}
    for k, (f, n) in enumerate(zip(forests, sizes, strict=True)):
        arrays.update({f"c{k}/{key}": v for key, v in forest_to_arrays(f).items()})
        arrays[f"c{k}/n_train"] = np.asarray([n])
    np.testing.assert_allclose(federated_forest_from_arrays(arrays).predict_proba(x), expected, atol=1e-9)


def test_rf_regimes(cfg):
    results, test = rf_regimes(client_physio_sets(cfg, seed=0), cfg, seed=0)
    assert [r.regime for r in results] == ["centralized", "local", "federated_forest"]
    assert all(0.3 < r.metrics["accuracy"] <= 1.0 for r in results)


def test_cnn_weights_roundtrip(cfg):
    a, b = build_cnn(cfg), build_cnn(cfg)
    named = get_named_weights(a)
    assert not any(k.startswith(("aug_", "drop")) for k in named)
    set_named_weights(b, named)
    for k, v in get_named_weights(b).items():
        np.testing.assert_array_equal(v, named[k])


@pytest.mark.parametrize("local_only", [False, True])
def test_cnn_federated_runs(cfg, local_only):
    images = load_fer(cfg)
    result = cnn_federated(images, client_image_sets(images, cfg, 0), cfg, seed=0, local_only=local_only)
    assert result.proba.shape == (70, 7) and len(result.history) == 2


def test_cnn_centralized_runs(cfg):
    result = cnn_centralized(load_fer(cfg), cfg, seed=0)
    assert 0.0 <= result.metrics["accuracy"] <= 1.0 and result.weights


def test_fusion_rules():
    pf = np.array([[0.7, 0.3] + [0] * 5, [0.4, 0.6] + [0] * 5])
    pp = np.array([[0.2, 0.8] + [0] * 5, [0.1, 0.9] + [0] * 5])
    assert fuse(pf, pp, "vote").argmax(axis=1).tolist() == [1, 1]  # disagreement -> more confident modality
    assert fuse(pf, pp, "average").argmax(axis=1).tolist() == [1, 1]
    np.testing.assert_allclose(fuse(pf, pp, "product").sum(axis=1), 1.0)
    fi, pi = label_matched_pairs(np.array([0, 1, 1, 6]), np.array([1, 1, 0]), seed=0)
    assert len(fi) == 3  # class 6 has no physiological partner
    assert (np.array([0, 1, 1, 6])[fi] == np.array([1, 1, 0])[pi]).all()


def test_metrics():
    m = classification_metrics(np.array([0, 1, 2]), np.eye(7)[[0, 1, 1]])
    assert m["accuracy"] == pytest.approx(2 / 3) and len(m["confusion"]) == 7


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_example_configs_load(path):
    load_config(path)


@pytest.mark.parametrize("n", [3, 5])
def test_flower_physio_partitions_cover_all_rows(cfg, n):
    from fedmultiemo.fl.task import physio_partition

    parts = [physio_partition(cfg, k, n) for k in range(n)]
    total = sum(len(p["train"]) + len(p["test"]) for p in parts)
    assert total == sum(len(pd.read_csv(f)) for f in PHYSIO)
