"""Explicit ECAPA initialization; independent of full-state Trial recovery."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agent.core.experiment_plan import (
    ADAPTATION_MODES,
    file_fingerprint,
    fingerprint,
)

UNFREEZE_MODULES = ("fc", "asp", "asp_bn", "mfa", "blocks.3")


def checkpoint_artifact(checkpoint, inference, *, source, overlap_check="unknown"):
    checkpoint = Path(checkpoint)
    artifact = {"path": str(checkpoint), "model_family": "ecapa_tdnn", "inference_spec": inference,
                "source": source, "overlap_check": overlap_check,
                "files": {name: {"path": str(path), "sha256": file_fingerprint(path)}
                          for name, path in (("embedding_model", checkpoint / "embedding_model.ckpt"),
                                             ("normalizer", checkpoint / "normalizer.ckpt")) if path.is_file()}}
    validate_adaptation({"mode": "pretrained_eval", "initialization": artifact})
    return artifact


def inference_spec(hparams):
    modules = hparams.get("modules", hparams)
    norm = modules["mean_var_norm"]
    features = modules["compute_features"]
    feature_fields = ("sample_rate", "n_fft", "win_length", "hop_length", "power", "n_mels",
                      "low_freq", "high_freq", "log_mel", "top_db", "normalized", "deltas",
                      "left_frames", "right_frames")
    return {"sample_rate": hparams.get("sample_rate", 16000),
            "features": repr(features),
            "feature_options": {name: {key: getattr(module, key) for key in feature_fields
                                       if isinstance(getattr(module, key, None), str | int | float | bool)}
                                for name, module in features.named_modules()},
            "normalization": {"class": f"{type(norm).__module__}.{type(norm).__qualname__}",
                              **{key: getattr(norm, key, None) for key in ("norm_type", "mean_norm", "std_norm")}}}


def validate_adaptation(spec):
    if not isinstance(spec, dict) or set(spec) - {"mode", "initialization", "unfreeze_modules", "plan_fingerprint"}:
        raise ValueError("unknown adaptation configuration fields")
    mode = spec.get("mode", "scratch")
    if mode not in ADAPTATION_MODES:
        raise ValueError("unsupported adaptation mode")
    init = spec.get("initialization") or {}
    if mode == "scratch":
        if init:
            raise ValueError("scratch cannot load initialization weights")
    else:
        if init.get("model_family") != "ecapa_tdnn" or not init.get("inference_spec"):
            raise ValueError("initialization must declare ECAPA inference features and normalization")
        if not init.get("source") or init.get("overlap_check") not in {"unknown", "disjoint", "overlap"}:
            raise ValueError("initialization must declare source and known data overlap status")
        files = init.get("files") or {}
        if "embedding_model" not in files or set(files) - {"embedding_model", "normalizer"}:
            raise ValueError("initialization requires embedding weights and optional normalizer only")
        if init["inference_spec"]["normalization"].get("norm_type") not in {None, "sentence"} and "normalizer" not in files:
            raise ValueError("stateful normalization requires an explicit normalizer artifact")
        for name, item in files.items():
            if file_fingerprint(item["path"]) != item["sha256"]:
                raise ValueError(f"initialization artifact changed: {name}")
    unfreeze = spec.get("unfreeze_modules") or []
    if mode == "partial_finetune":
        if not unfreeze or len(set(unfreeze)) != len(unfreeze) or any(x not in UNFREEZE_MODULES for x in unfreeze):
            raise ValueError(f"unfreeze_modules must select declared ECAPA blocks: {UNFREEZE_MODULES}")
    elif unfreeze:
        raise ValueError("unfreeze_modules only applies to partial_finetune")
    return spec


def load_initialization(hparams, artifact):
    import torch

    if inference_spec(hparams) != artifact["inference_spec"]:
        raise ValueError("pretrained feature/normalization configuration is incompatible")
    modules = hparams.get("modules", hparams)
    files = artifact["files"]
    modules["embedding_model"].load_state_dict(
        torch.load(files["embedding_model"]["path"], map_location="cpu", weights_only=True), strict=True)
    if "normalizer" in files:
        norm = modules["mean_var_norm"]
        if hasattr(norm, "_load"):
            norm._load(files["normalizer"]["path"], end_of_epoch=True)
        else:
            norm.load_state_dict(torch.load(files["normalizer"]["path"], map_location="cpu", weights_only=True), strict=True)


def enforce_frozen_modules(modules, spec):
    if spec.get("mode") != "partial_finetune":
        return
    # Brain.train() is called every epoch; restore frozen BN/dropout behavior.
    for key in ("embedding_model", "compute_features", "mean_var_norm"):
        modules[key].eval()
    embedding = modules["embedding_model"]
    embedding = getattr(embedding, "module", embedding)
    for name in spec["unfreeze_modules"]:
        embedding.get_submodule(name).train()


@dataclass
class TrainableOptimizer:
    factory: object

    def __call__(self, parameters):
        return self.factory(p for p in parameters if p.requires_grad)


def initialize_training(hparams, spec):
    validate_adaptation(spec)
    mode = spec.get("mode", "scratch")
    if mode == "pretrained_eval":
        raise ValueError("pretrained_eval must not dispatch training")
    modules = hparams["modules"]
    if mode != "scratch":
        load_initialization(hparams, spec["initialization"])
    if mode == "partial_finetune":
        embedding = modules["embedding_model"]
        for name in spec["unfreeze_modules"]:
            if name not in dict(embedding.named_modules()):
                raise ValueError(f"ECAPA module unavailable: {name}")
        for key, module in modules.items():
            for parameter in module.parameters():
                parameter.requires_grad_(key == "classifier")
        for name in spec["unfreeze_modules"]:
            for parameter in embedding.get_submodule(name).parameters():
                parameter.requires_grad_(True)
        enforce_frozen_modules(modules, spec)
    hparams["opt_class"] = TrainableOptimizer(hparams["opt_class"])
    names = [f"{key}.{name}" for key, module in modules.items()
             for name, parameter in module.named_parameters() if parameter.requires_grad]
    evidence = {"mode": mode, "initialization_fingerprint": fingerprint(spec.get("initialization") or {}),
                "unfreeze_modules": spec.get("unfreeze_modules") or [], "trainable_parameters": names,
                "trainable_parameter_count": sum(p.numel() for module in modules.values() for p in module.parameters() if p.requires_grad),
                "inference_spec": inference_spec(hparams), "plan_fingerprint": spec.get("plan_fingerprint")}
    hparams["model_adaptation"] = spec
    return evidence
