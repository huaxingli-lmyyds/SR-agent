from copy import deepcopy
from functools import partial

import pytest

from agent.core.experiment_plan import file_fingerprint
from agent.models.adaptation import (
    enforce_frozen_modules,
    inference_spec,
    initialize_training,
    validate_adaptation,
)
from agent.runners.speechbrain_distributed import training_runtime_signature


def setup_model(tmp_path):
    torch = pytest.importorskip("torch")

    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(3)
            self.fc = torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.fc(self.bn(x))

    modules = {"embedding_model": Embedding(), "classifier": torch.nn.Linear(2, 5),
               "compute_features": torch.nn.Identity(), "mean_var_norm": torch.nn.Identity()}
    params = {"modules": modules, "opt_class": partial(torch.optim.SGD, lr=0.1)}
    checkpoint = tmp_path / "embedding.ckpt"
    torch.save(modules["embedding_model"].state_dict(), checkpoint)
    artifact = {"model_family": "ecapa_tdnn", "inference_spec": inference_spec(params),
                "files": {"embedding_model": {"path": str(checkpoint), "sha256": file_fingerprint(checkpoint)}},
                "source": "test-only", "overlap_check": "disjoint"}
    return torch, params, artifact


def test_partial_finetuning_freezes_optimizer_and_batchnorm(tmp_path):
    torch, params, artifact = setup_model(tmp_path)
    spec = {"mode": "partial_finetune", "initialization": artifact, "unfreeze_modules": ["fc"]}
    report = initialize_training(params, spec)
    modules = params["modules"]
    before = deepcopy(modules["embedding_model"].state_dict())
    optimizer = params["opt_class"](p for m in modules.values() for p in m.parameters())
    for module in modules.values():
        module.train()
    enforce_frozen_modules(modules, spec)
    output = modules["classifier"](modules["embedding_model"](torch.randn(6, 3)))
    output.square().sum().backward()
    optimizer.step()
    after = modules["embedding_model"].state_dict()
    assert torch.equal(before["bn.running_mean"], after["bn.running_mean"])
    assert torch.equal(before["bn.weight"], after["bn.weight"])
    assert not torch.equal(before["fc.weight"], after["fc.weight"])
    assert all(p.requires_grad for g in optimizer.param_groups for p in g["params"])
    assert "embedding_model.bn.weight" not in report["trainable_parameters"]
    assert modules["classifier"].out_features == 5  # pretrained speaker classifier never loaded


def test_initialization_strictness_and_fresh_classifier(tmp_path):
    torch, params, artifact = setup_model(tmp_path)
    classifier = deepcopy(params["modules"]["classifier"].state_dict())
    initialize_training(params, {"mode": "full_finetune", "initialization": artifact})
    assert torch.equal(classifier["weight"], params["modules"]["classifier"].weight)
    bad = deepcopy(artifact)
    bad["inference_spec"]["sample_rate"] = 8000
    with pytest.raises(ValueError, match="incompatible"):
        initialize_training(params, {"mode": "full_finetune", "initialization": bad})
    bad = deepcopy(artifact)
    bad["inference_spec"]["normalization"]["norm_type"] = "global"
    with pytest.raises(ValueError, match="normalizer artifact"):
        validate_adaptation({"mode": "pretrained_eval", "initialization": bad})
    with pytest.raises(ValueError, match="must not dispatch"):
        initialize_training(params, {"mode": "pretrained_eval", "initialization": artifact})
    with pytest.raises(ValueError, match="declared ECAPA"):
        initialize_training(params, {"mode": "partial_finetune", "initialization": artifact, "unfreeze_modules": ["bad"]})
    from pathlib import Path
    Path(artifact["files"]["embedding_model"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        validate_adaptation({"mode": "full_finetune", "initialization": artifact})


def test_adaptation_changes_hpo_runtime_signature():
    assert training_runtime_signature({}) != training_runtime_signature({"model_adaptation": {"mode": "scratch"}})


def test_global_normalizer_state_is_restored(tmp_path):
    torch, params, artifact = setup_model(tmp_path)
    from agent.runners.speechbrain_dependency import require_speechbrain
    require_speechbrain()
    from agent.models.adaptation import checkpoint_artifact, load_initialization
    from speechbrain.processing.features import InputNormalization
    norm = InputNormalization(norm_type="global")
    params["modules"]["mean_var_norm"] = norm
    norm(torch.randn(2, 6, 3), torch.ones(2))
    expected = norm.glob_mean.clone()
    path = tmp_path / "model"
    path.mkdir()
    torch.save(params["modules"]["embedding_model"].state_dict(), path / "embedding_model.ckpt")
    norm._save(path / "normalizer.ckpt")
    artifact = checkpoint_artifact(path, inference_spec(params), source="synthetic", overlap_check="disjoint")
    replacement = InputNormalization(norm_type="global")
    params["modules"]["mean_var_norm"] = replacement
    load_initialization(params, artifact)
    assert torch.equal(expected, replacement.glob_mean)
