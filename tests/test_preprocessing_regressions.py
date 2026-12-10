import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pokegen import provenance
from pokegen.features import reframe
from pokegen.probe import load


def test_reframe_preserves_translucent_alpha():
    image = Image.new("RGBA", (10, 10), (255, 0, 0, 128))
    result = np.asarray(reframe(image))
    assert tuple(result[5, 5]) == (255, 0, 0, 128)


def test_probe_checks_missing_and_duplicate_ids(tmp_path):
    pd.DataFrame(
        {
            "page_id": ["a", "b"],
            "form_index": [0, 0],
            "species_gen": [1, 2],
            "image_path": ["a.png", "b.png"],
        }
    ).to_csv(tmp_path / "dataset.csv", index=False)
    p = tmp_path / "features.npz"
    np.savez(p, page_id=["a"], x=np.ones((1, 2)))
    with pytest.raises(ValueError, match="missing"):
        load(tmp_path, p, "species_gen", True)
    np.savez(p, page_id=["a", "a"], x=np.ones((2, 2)))
    with pytest.raises(ValueError, match="duplicate"):
        load(tmp_path, p, "species_gen", True)
    (tmp_path / "a.png").write_bytes(b"image a")
    (tmp_path / "b.png").write_bytes(b"image b")
    meta = provenance.metadata(
        tmp_path,
        ["b", "a"],
        variant="base",
        backbone="test",
        img_size=1,
        pool="default",
        weights="abc",
    )
    provenance.save_features(p, ["b", "a"], np.array([[2], [1]]), meta)
    _, x = load(tmp_path, p, "species_gen", True)
    assert x[:, 0].tolist() == [1, 2]
    (tmp_path / "a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="provenance mismatch"):
        load(tmp_path, p, "species_gen", True)


def test_loss_is_weighted_by_batch_size():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from pokegen.train import evaluate

    class Dummy(torch.nn.Module):
        def forward(self, x):
            return x

        def loss(self, logits, y):
            return logits[:, 0].mean()

        def predict(self, logits):
            return logits[:, 0].long()

    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0], [1.0], [9.0]]), torch.zeros(3)), batch_size=2
    )
    _, loss = evaluate(Dummy(), loader, "cpu")
    assert loss == pytest.approx(11 / 3)


def test_missing_or_incompatible_provenance_is_rejected(tmp_path):
    pd.DataFrame({"page_id": ["a"], "image_path": ["a.png"]}).to_csv(
        tmp_path / "dataset.csv", index=False
    )
    (tmp_path / "a.png").write_bytes(b"image")
    p = tmp_path / "x.npz"
    np.savez(p, page_id=["a"], x=[[1]])
    with np.load(p) as archive, pytest.raises(ValueError, match="missing"):
        provenance.validate(archive, tmp_path)
    meta = provenance.metadata(
        tmp_path,
        ["a"],
        variant="base",
        backbone="test",
        img_size=1,
        pool="default",
        weights="abc",
        run_id="one",
    )
    provenance.save_features(p, ["a"], np.array([[1]]), meta)
    with np.load(p) as archive, pytest.raises(ValueError, match="run_id"):
        provenance.validate(archive, tmp_path, {"run_id": "two"})
    with np.load(p) as archive:
        metadata = archive["metadata"].copy()
    np.savez(p, page_id=["a"], x=[[2]], metadata=metadata)
    with np.load(p) as archive, pytest.raises(ValueError, match="features_sha256"):
        provenance.validate(archive, tmp_path)


def test_model_hash_changes_with_weights():
    import torch

    model = torch.nn.Linear(2, 1)
    first = provenance.model_hash(model)
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert provenance.model_hash(model) != first


def test_base_analysis_rejects_grayscale_features(tmp_path, monkeypatch):
    from pokegen import analysis

    pd.DataFrame({"page_id": ["a"], "image_path": ["a.png"]}).to_csv(
        tmp_path / "dataset.csv", index=False
    )
    (tmp_path / "a.png").write_bytes(b"image")
    monkeypatch.setattr(analysis, "BACKBONE", "test")
    monkeypatch.setattr(analysis, "IMG_SIZE", 1)
    meta = provenance.metadata(
        tmp_path,
        ["a"],
        variant="grayscale",
        backbone="test",
        img_size=1,
        pool="clsmean",
        weights="abc",
    )
    p = tmp_path / "x.npz"
    provenance.save_features(p, ["a"], np.array([[1]]), meta)
    with np.load(p) as archive, pytest.raises(ValueError, match="altered variant"):
        analysis.validate_base_features(archive, tmp_path)


def test_embed_records_loaded_model_and_excludes_prefix_tokens(monkeypatch, tmp_path):
    import torch

    from pokegen import features

    class FakeModel(torch.nn.Module):
        num_prefix_tokens = 2

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([3.0]))

        def forward_features(self, batch):
            return torch.tensor([[[1.0], [99.0], [2.0], [4.0]]]).repeat(len(batch), 1, 1)

        def forward_head(self, tokens, pre_logits):
            return tokens[:, 0]

    model = FakeModel()
    monkeypatch.setattr(features.timm, "create_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(features.timm.data, "resolve_data_config", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        features.timm.data, "create_transform", lambda **kwargs: lambda image: torch.zeros(1)
    )
    info = {}
    result = features.embed([tmp_path / "unused"], "fake", "cpu", 1, lambda _: None, 16, info)
    assert result["clsmean"].tolist() == [[1.0, 3.0]]
    assert info["weights_sha256"] == provenance.model_hash(model)
    assert info["resolved_data_config"]["input_size"] == (3, 16, 16)


def test_patch_contributions_sum_to_centered_patch_logit():
    from types import SimpleNamespace

    from pokegen.analysis import patch_logit_contributions

    patches = np.array([[2.0, 5.0], [4.0, 9.0]])
    scaler = SimpleNamespace(
        mean_=np.array([0.0, 0.0, 1.0, 3.0]), scale_=np.array([1.0, 1.0, 2.0, 4.0])
    )
    lr = SimpleNamespace(coef_=np.array([[0.0, 0.0, 2.0, -3.0], [0.0, 0.0, -1.0, 1.0]]))
    actual = patch_logit_contributions(patches, scaler, lr, 1).sum()
    centered_coef = lr.coef_[0, 2:] - lr.coef_[:, 2:].mean(axis=0)
    expected = centered_coef @ ((patches.mean(axis=0) - scaler.mean_[2:]) / scaler.scale_[2:])
    assert actual == pytest.approx(expected)
