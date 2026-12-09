"""Low-level SpeechBrain execution functions used by SpeechBrainRunnerAdapter."""

from __future__ import annotations

from typing import Optional, Dict, Any, List, Tuple, Union
from pathlib import Path
from contextlib import contextmanager
from functools import partial
import csv
import gc
import hashlib
import json
import re
import random
import os
import shutil
from tempfile import TemporaryDirectory
import traceback

from filelock import FileLock

from agent.utils.path_tool import (
    get_prep_cache_dir,
    is_remote_path,
    resolve_config_path,
    resolve_config_value_path,
    resolve_data_path,
    resolve_project_path,
)
from agent.runners.speechbrain_dependency import patch_torchaudio_compatibility, require_speechbrain
from agent.utils.logger import progressbar_enabled

patch_torchaudio_compatibility()

def _format_exception(exc: Exception) -> str:
    """Return an actionable exception summary with traceback context."""
    return f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

try:
    from recipes.voxceleb import train_speaker_embeddings as _TRAIN_RECIPE_MODULE
    _TRAIN_RECIPE_ERROR = None
except Exception as exc:
    _TRAIN_RECIPE_MODULE = None
    _TRAIN_RECIPE_ERROR = _format_exception(exc)

try:
    from recipes.voxceleb import speaker_verification_cosine as _VERIFICATION_MODULE
    _VERIFICATION_ERROR = None
except Exception as exc:
    _VERIFICATION_MODULE = None
    _VERIFICATION_ERROR = _format_exception(exc)

try:
    from recipes.voxceleb import voxceleb_prepare as _PREPARE_MODULE
    _PREPARE_ERROR = None
except Exception as exc:
    _PREPARE_MODULE = None
    _PREPARE_ERROR = _format_exception(exc)


def _load_hyperpyyaml_config(
    config_path: str,
    overrides: Optional[Union[List[str], Dict[str, Any]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        from hyperpyyaml import load_hyperpyyaml

        normalized_overrides: Union[List[str], Dict[str, Any]]
        if isinstance(overrides, dict):
            normalized_overrides = overrides
        elif isinstance(overrides, list):
            normalized_overrides = overrides
        else:
            normalized_overrides = []

        config_path = str(resolve_config_path(config_path))
        with open(config_path, encoding="utf-8") as fin:
            params = load_hyperpyyaml(fin, normalized_overrides)
        return params, None
    except Exception as exc:
        return None, _format_exception(exc)



def _runtime_options_from_overrides(
    overrides: Union[List[str], Dict[str, Any]],
) -> Tuple[Union[List[str], Dict[str, Any]], Dict[str, Any]]:
    if isinstance(overrides, dict):
        normalized = dict(overrides)
        raw = normalized.pop("_run_opts", {}) or {}
        return normalized, dict(raw) if isinstance(raw, dict) else {}
    return overrides, {}


def _bind_training_speaker_count(
    config_path: str,
    overrides: Union[List[str], Dict[str, Any]],
) -> Optional[int]:
    """Bind the classifier width to speakers allowed by the protocol."""
    if not isinstance(overrides, dict):
        return None
    source = Path(config_path).read_text(encoding="utf-8")
    if re.search(r"(?m)^out_n_neurons\s*:", source) is None:
        return None
    data_folder = overrides.get("data_folder")
    exclusion_pairs = overrides.get("verification_file")
    if (
        not data_folder
        or not exclusion_pairs
        or is_remote_path(str(exclusion_pairs))
    ):
        return None
    from recipes.voxceleb.speaker_inventory import (
        eligible_training_speaker_ids,
    )

    speaker_count = len(
        eligible_training_speaker_ids(data_folder, exclusion_pairs)
    )
    overrides["out_n_neurons"] = speaker_count
    return speaker_count


def _training_annotation_speaker_count(annotation: str | Path) -> int:
    path = Path(annotation)
    speakers: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "spk_id" not in reader.fieldnames:
            raise ValueError(f"training annotation has no spk_id column: {path}")
        for row in reader:
            speaker = str(row.get("spk_id") or "").strip()
            if speaker:
                speakers.add(speaker)
    if not speakers:
        raise ValueError(f"training annotation contains no speakers: {path}")
    return len(speakers)


def _augmentation_annotation_ready(annotation: Any) -> bool:
    """Accept only a nonempty SpeechBrain augmentation annotation."""
    if not annotation:
        return False
    path = Path(str(annotation))
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"ID", "duration", "wav", "wav_format", "wav_opts"}
            return required.issubset(reader.fieldnames or []) and next(
                reader, None
            ) is not None
    except (OSError, csv.Error, UnicodeError):
        return False


def _prepare_augmentation_annotation(prepare, annotation, kind):
    if not annotation:
        prepare()
        return
    if _augmentation_annotation_ready(annotation):
        return
    path = Path(annotation)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if not _augmentation_annotation_ready(path):
            prepare()
        if not _augmentation_annotation_ready(path):
            raise RuntimeError(f"{kind} augmentation preparation did not create a valid annotation: {path}")


def _prepare_augmentation_inputs(sb: Any, hparams: Dict[str, Any]) -> None:
    """Every rank enters the barrier; only the main rank checks and builds the CSV."""
    for kind in ("noise", "rir"):
        prepare = hparams.get(f"prepare_{kind}_data")
        if prepare is None:
            continue
        annotation = hparams.get(f"{kind}_annotation")
        sb.utils.distributed.run_on_main(partial(_prepare_augmentation_annotation, prepare, annotation, kind))


def _resolve_run_opts(
    torch_module: Any, requested: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    run_opts = dict(requested or {})
    device = str(run_opts.get("device") or "auto").strip().lower()
    if device in {"", "auto"}:
        device = "cuda" if torch_module.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch_module.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for SpeechBrain training/evaluation, but "
                "torch.cuda.is_available() is False. Check the CUDA-matched "
                "torch installation and CUDA_VISIBLE_DEVICES."
            )
        if ":" in device:
            try:
                torch_module.cuda.set_device(int(device.split(":", 1)[1]))
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f"invalid CUDA device requested: {device}") from exc
    run_opts["device"] = device
    return run_opts


def _distributed_runtime_from_run_opts(
    requested: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Remove SR-agent metadata before SpeechBrain validates run_opts."""
    run_opts = dict(requested or {})
    metadata = {
        "enabled": bool(run_opts.get("distributed_launch")),
        "world_size": int(run_opts.pop("_sr_world_size", 1) or 1),
        "devices": list(run_opts.pop("_sr_devices", []) or []),
        "batch_size_semantics": str(
            run_opts.pop("_sr_batch_size_semantics", "per_device")
        ),
        "backend": run_opts.get("distributed_backend"),
        "rank": int(os.environ.get("RANK", "0")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
    }
    return run_opts, metadata


def _apply_distributed_batch_size(
    hparams: Dict[str, Any], metadata: Dict[str, Any]
) -> None:
    if not metadata.get("enabled"):
        hparams["global_batch_size"] = hparams.get("batch_size")
        hparams["batch_size_per_device"] = hparams.get("batch_size")
        return
    semantics = metadata.get("batch_size_semantics")
    world_size = int(metadata.get("world_size") or 1)
    raw_batch_size = hparams.get("batch_size")
    if isinstance(raw_batch_size, bool) or not isinstance(raw_batch_size, int):
        raise ValueError("DDP requires integer batch_size in the training config")
    if raw_batch_size <= 0:
        raise ValueError("DDP batch_size must be positive")
    if semantics == "global":
        if raw_batch_size % world_size != 0:
            raise ValueError(
                f"global batch_size {raw_batch_size} is not divisible by "
                f"DDP world_size {world_size}"
            )
        per_device = raw_batch_size // world_size
    elif semantics == "per_device":
        per_device = raw_batch_size
    else:
        raise ValueError("DDP batch_size_semantics must be global or per_device")
    hparams["global_batch_size"] = (
        raw_batch_size if semantics == "global" else raw_batch_size * world_size
    )
    hparams["batch_size_per_device"] = per_device
    hparams["batch_size"] = per_device
    dataloader_options = dict(hparams.get("dataloader_options") or {})
    dataloader_options["batch_size"] = per_device
    hparams["dataloader_options"] = dataloader_options


def _extract_best_valid_error_rate(train_log_path: Path) -> Optional[float]:
    if not train_log_path.exists():
        return None

    pattern = re.compile(
        r"valid ErrorRate:\s*([\d.eE+-]+)"
    )
    best = None
    with train_log_path.open("r", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            match = pattern.search(line)
            if not match:
                continue
            try:
                value = float(match.group(1))
            except ValueError:
                continue
            if best is None or value < best:
                best = value
    return best


def _device_runtime(torch_module: Any, run_opts: Dict[str, Any]) -> Dict[str, Any]:
    runtime = {"run_opts": dict(run_opts)}
    device = str(run_opts.get("device") or "cpu")
    if device.startswith("cuda"):
        runtime["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        runtime["device_name"] = torch_module.cuda.get_device_name(device)
    return runtime


def _get_prep_cache_dir(tag: str, root: Optional[str] = None) -> Path:
    cache_dir = resolve_project_path(root) / tag if root else get_prep_cache_dir(tag)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _prep_cache_tag(stage: str, **parameters: Any) -> str:
    payload = json.dumps(parameters, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{stage}_{digest}"


@contextmanager
def _data_prep_random_state(seed):
    """Do not let a cold preparation cache consume the training RNG stream."""
    state = random.getstate()
    try:
        if seed is not None:
            random.seed(seed)
        yield
    finally:
        if seed is not None:
            random.setstate(state)


def _prepare_cached_data(stage, params, splits, sentence_len, random_segment=False):
    arguments = {
        "data_folder": params["data_folder"],
        "verification_file": params["verification_file"],
        "split_ratio": params["split_ratio"],
        "sentence_len": sentence_len,
        "splits": splits,
        "skip_prep": False,
        "source": params.get("voxceleb_source"),
        "random_segment": random_segment,
        "amp_th": params.get("amp_th", 5e-4),
        "split_speaker": params.get("split_speaker", False),
        "data_prep_seed": params.get("data_prep_seed"),
    }
    if params.get("split_unit") is not None:
        arguments["split_unit"] = params["split_unit"]
    pairs = Path(arguments["verification_file"])
    pairs_hash = hashlib.sha256(pairs.read_bytes()).hexdigest() if pairs.is_file() else None
    cache_dir = _get_prep_cache_dir(
        _prep_cache_tag(stage, **arguments, pairs_sha256=pairs_hash), params.get("prep_cache_root")
    )
    with FileLock(cache_dir / ".prepare.lock"):
        result = run_data_prep(**arguments, save_folder=str(cache_dir))
    if (params.get("prep_cache_root") or pairs_hash) and result.get("status") != "success":
        # An isolated benchmark must not fall back to different preparation semantics.
        raise RuntimeError(f"isolated data preparation failed: {result.get('error')}")
    return result


def _required_prep_files(splits: List[str], verification_file: str) -> List[str]:
    files = ["opt_voxceleb_prepare.pkl"]
    if "train" in splits:
        files.append("train.csv")
    if "dev" in splits:
        files.append("dev.csv")
    if "test" in splits:
        files.extend(["test.csv", "enrol.csv"])
    files.append(os.path.basename(verification_file))
    return files


def _evaluation_splits(normalization_mode: Optional[str]) -> List[str]:
    """Prepare cohort data only when score normalization requires it."""
    return ["train", "test"] if normalization_mode else ["test"]


def _link_from_cache(cache_dir: Path, save_dir: Path, files: List[str]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=save_dir) as temporary:
        for name in files:
            src = cache_dir / name
            dst = save_dir / name
            if not src.is_file():
                raise FileNotFoundError(f"data preparation did not publish {src}")
            if dst.exists() and dst.samefile(src):
                continue
            staged = Path(temporary) / name
            try:
                os.symlink(src.resolve(), staged)
            except OSError:
                shutil.copy2(src, staged)
            os.replace(staged, dst)


def _bind_evaluation_cohort(params, exclusions, prepared):
    """Resolve the CSV used for normalization under the frozen training exclusion scope."""
    from recipes.voxceleb.speaker_inventory import excluded_speaker_ids

    configured = resolve_project_path(params["train_data"])
    if configured == (Path(params["save_folder"]) / "train.csv").resolve():
        if prepared:
            from agent.data_processing.preparation import prepared_training_overrides
            configured = Path(prepared_training_overrides(prepared)["train_annotation"])
        else:
            cohort = {**params, "verification_file": exclusions,
                      "data_prep_seed": params.get("data_prep_seed") or 0}
            result = _prepare_cached_data("cohort", cohort, ["train"], 3.0)
            configured = Path(result["save_folder"]) / "train.csv"
    excluded = excluded_speaker_ids(exclusions)
    with configured.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if "spk_id" not in (rows.fieldnames or ()):
            raise ValueError("normalization cohort CSV requires spk_id")
        for row in rows:
            if not row["spk_id"] or row["spk_id"] in excluded:
                raise ValueError(f"invalid or excluded speaker in normalization cohort: {row['spk_id']!r}")
    params["train_data"] = str(configured)


def run_data_prep(
    data_folder: str,
    save_folder: str,
    verification_file: str,
    split_ratio: List[Any],
    sentence_len: float,
    splits: List[str],
    skip_prep: bool,
    source: Optional[str],
    random_segment: bool,
    amp_th: float,
    split_speaker: bool,
    data_prep_seed: Optional[int] = None,
    split_unit: str = "utterance",
) -> Dict[str, Any]:
    try:
        require_speechbrain()
        from speechbrain.utils.data_utils import download_file

        data_folder = str(resolve_data_path(data_folder))
        save_folder = str(resolve_project_path(save_folder))
        if source and not is_remote_path(source):
            source = str(resolve_project_path(source))

        if _PREPARE_MODULE is None:
            return {
                "status": "failed",
                "error": _PREPARE_ERROR or "Prepare module failed to load",
                "verification_local": None,
                "save_folder": str(save_folder),
            }

        prepare_module = _PREPARE_MODULE

        save_path = Path(save_folder)
        save_path.mkdir(parents=True, exist_ok=True)
        verification_local = save_path / os.path.basename(str(verification_file))
        source_pairs = Path(verification_file)
        if source_pairs.is_file():
            if (not verification_local.is_file()
                    or source_pairs.read_bytes() != verification_local.read_bytes()):
                with TemporaryDirectory(dir=save_path) as temporary:
                    staged = Path(temporary) / verification_local.name
                    shutil.copyfile(source_pairs, staged)
                    os.replace(staged, verification_local)
        else:
            download_file(str(verification_file), str(verification_local))
        with _data_prep_random_state(data_prep_seed):
            prepare_module.prepare_voxceleb(
                data_folder=data_folder,
                save_folder=str(save_folder),
                verification_pairs_file=str(verification_local),
                splits=splits,
                split_ratio=split_ratio,
                seg_dur=sentence_len,
                amp_th=amp_th,
                source=source,
                split_speaker=split_speaker,
                random_segment=random_segment,
                skip_prep=skip_prep,
                split_unit=split_unit,
            )

        return {
            "status": "success",
            "error": None,
            "verification_local": str(verification_local),
            "save_folder": str(save_folder),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "error": _format_exception(exc),
            "verification_local": None,
            "save_folder": str(save_folder),
        }


def run_evaluation(
    config_path: str,
    model_path: Optional[str] = None,
    data_folder: Optional[str] = None,
    overrides: Optional[Union[List[str], Dict[str, Any]]] = None,
    run_opts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    torch_module = None
    verification_module = None
    params = None
    try:
        from agent.runners.speechbrain_validation import validate_verification_config

        validate_verification_config(config_path)
        require_speechbrain()
        import torch
        import speechbrain as sb

        torch_module = torch

        if _VERIFICATION_MODULE is None:
            return {
                "status": "failed",
                "error": _VERIFICATION_ERROR or "Verification module failed to load",
                "eer": None,
                "min_dcf": None,
                "output_folder": None,
                "scores_path": None,
            }

        if _PREPARE_MODULE is None:
            return {
                "status": "failed",
                "error": _PREPARE_ERROR or "Prepare module failed to load",
                "eer": None,
                "min_dcf": None,
                "output_folder": None,
                "scores_path": None,
            }

        verification_module = _VERIFICATION_MODULE
        prepare_module = _PREPARE_MODULE

        config_path = str(resolve_config_path(config_path))
        if not Path(config_path).exists():
            return {
                "status": "failed",
                "error": f"Config not found: {config_path}",
                "eer": None,
                "min_dcf": None,
                "output_folder": None,
                "scores_path": None,
            }

        cohort_exclusions = prepared = short_seconds = initialization = None
        if isinstance(overrides, dict):
            overrides, override_run_opts = _runtime_options_from_overrides(overrides)
            cohort_exclusions = overrides.pop("_cohort_exclusions", None)
            short_seconds = overrides.pop("_validation_short_seconds", None)
            prepared = overrides.pop("_prepared_data", None)
            initialization = overrides.pop("_model_initialization", None)
        else:
            overrides = list(overrides or [])
            override_run_opts = {}
        run_opts = {**override_run_opts, **dict(run_opts or {})}

        if data_folder:
            if isinstance(overrides, dict):
                overrides["data_folder"] = data_folder
            else:
                overrides.append(f"data_folder: {data_folder}")
        if model_path:
            if isinstance(overrides, dict):
                overrides["pretrain_path"] = model_path
            else:
                overrides.append(f"pretrain_path: {model_path}")
                
        run_opts = _resolve_run_opts(torch, run_opts)
        print(f"SR-agent SpeechBrain evaluation run_opts: {run_opts}", flush=True)

        params, err = _load_hyperpyyaml_config(config_path, overrides)
        if err:
            return {
                "status": "failed",
                "error": err,
                "eer": None,
                "min_dcf": None,
                "output_folder": None,
                "scores_path": None,
            }

        params["data_folder"] = str(resolve_data_path(params.get("data_folder")))
        for key in ("output_folder", "save_folder"):
            resolved = resolve_config_value_path(params.get(key))
            if resolved is not None:
                params[key] = str(resolved)

        normalization_mode = verification_module.score_norm_mode(params)
        if normalization_mode and cohort_exclusions:
            _bind_evaluation_cohort(params, cohort_exclusions, prepared)
        splits = _evaluation_splits(normalization_mode if not cohort_exclusions else None)
        cache_result = _prepare_cached_data("eval", params, splits, 3.0)

        if cache_result.get("status") == "success":
            required_files = _required_prep_files(splits, params["verification_file"])
            _link_from_cache(Path(cache_result["save_folder"]), Path(params["save_folder"]), required_files)
            params["skip_prep"] = True

        veri_file_path = os.path.join(
            params["save_folder"], os.path.basename(params["verification_file"])
        )
        if not Path(veri_file_path).exists():
            verification_module.download_file(params["verification_file"], veri_file_path)

        sb.core.create_experiment_directory(
            experiment_directory=params["output_folder"],
            hyperparams_to_save=config_path,
            overrides=overrides,
        )

        if not params.get("skip_prep", False):
            prepare_module.prepare_voxceleb(
                data_folder=params["data_folder"],
                save_folder=params["save_folder"],
                verification_pairs_file=veri_file_path,
                splits=splits,
                split_ratio=params["split_ratio"],
                seg_dur=3.0,
                skip_prep=params["skip_prep"],
                source=(params.get("voxceleb_source")),
            )

        verification_module.params = params
        verification_module.run_opts = run_opts
        train_dataloader, enrol_dataloader, test_dataloader = (
            verification_module.dataio_prep(params)
        )

        if initialization:
            from agent.models.adaptation import validate_adaptation, load_initialization
            validate_adaptation({"mode": "pretrained_eval", "initialization": initialization})
            load_initialization(params, initialization)
        elif os.name == "nt":
            from speechbrain.utils.fetching import LocalStrategy
            params["pretrainer"].collect_files(local_strategy=LocalStrategy.COPY)
        else:
            params["pretrainer"].collect_files()
        if not initialization:
            params["pretrainer"].load_collected()
        params["embedding_model"].eval()
        params["embedding_model"].to(run_opts["device"])

        verification_module.enrol_dict = verification_module.compute_embedding_loop(
            enrol_dataloader
        )
        verification_module.test_dict = verification_module.compute_embedding_loop(
            test_dataloader
        )
        if normalization_mode:
            if train_dataloader is None:
                raise RuntimeError(
                    f"{normalization_mode} requires a cohort train dataloader"
                )
            verification_module.train_dict = verification_module.compute_embedding_loop(
                train_dataloader
            )

        with open(veri_file_path, encoding="utf-8-sig") as f:
            veri_test = [line.rstrip() for line in f]

        positive_scores, negative_scores = verification_module.get_verification_scores(
            veri_test
        )

        from agent.utils.metrics import MetricsCalculator

        # Recipe scores may be scalar tensors (including CUDA tensors).
        positive_scores = [float(value) for value in positive_scores]
        negative_scores = [float(value) for value in negative_scores]
        MetricsCalculator.validate_score_arrays(positive_scores, negative_scores)

        eer, threshold = verification_module.EER(
            torch.tensor(positive_scores), torch.tensor(negative_scores)
        )
        min_dcf, _ = verification_module.minDCF(
            torch.tensor(positive_scores), torch.tensor(negative_scores)
        )

        scores_path = Path(params["output_folder"]) / "scores.txt"
        diagnostics = {}
        if short_seconds is not None:
            from recipes.voxceleb.verification_groups import duration_errors
            diagnostics["duration_errors"] = duration_errors(
                veri_test, positive_scores, negative_scores, float(threshold), short_seconds,
                params["enrol_data"], params["test_data"])

        return {
            "status": "success",
            "error": None,
            "eer": float(eer),
            "min_dcf": float(min_dcf) * 100,
            "output_folder": str(params["output_folder"]),
            "scores_path": str(scores_path),
            **diagnostics,
            "runtime": _device_runtime(torch, run_opts),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "error": _format_exception(exc),
            "eer": None,
            "min_dcf": None,
            "output_folder": None,
            "scores_path": None,
        }
    finally:
        _release_evaluation_runtime(torch_module, verification_module, params)


def _release_evaluation_runtime(
    torch_module: Any,
    verification_module: Any,
    params: Optional[Dict[str, Any]],
) -> None:
    """Drop recipe-global CUDA references before releasing allocator caches."""
    if verification_module is not None:
        for name in ("enrol_dict", "test_dict", "train_dict"):
            value = getattr(verification_module, name, None)
            if isinstance(value, dict):
                value.clear()
            setattr(verification_module, name, {})
        # The recipe treats these as mutable module globals.  Do not leave the
        # HyperPyYAML object graph (model, pretrainer, feature modules) reachable
        # after a direct backend call.
        verification_module.params = {}
        verification_module.run_opts = {}
    if isinstance(params, dict):
        params.clear()
    gc.collect()
    cuda = getattr(torch_module, "cuda", None) if torch_module is not None else None
    if cuda is None:
        return
    try:
        if cuda.is_available():
            try:
                cuda.synchronize()
            except (RuntimeError, TypeError):
                pass
            cuda.empty_cache()
            ipc_collect = getattr(cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
    except (RuntimeError, TypeError):
        # Cleanup must never replace the real evaluation result/error.
        pass


def run_training(config_path: str, overrides: Union[List[str], Dict[str, Any]]) -> Dict[str, Any]:
    """
    Run SpeechBrain training pipeline.

    Returns:
        {"status": "success"|"failed", "valid_error_rate": float|None, "error": str|None}
    """
    try:
        require_speechbrain()
        import torch
        import speechbrain as sb

        if _TRAIN_RECIPE_MODULE is None:
            return {
                "status": "failed",
                "valid_error_rate": None,
                "error": _TRAIN_RECIPE_ERROR or "Training recipe failed to load",
            }

        if _PREPARE_MODULE is None:
            return {
                "status": "failed",
                "valid_error_rate": None,
                "error": _PREPARE_ERROR or "Prepare module failed to load",
            }

        recipe = _TRAIN_RECIPE_MODULE
        prepare_module = _PREPARE_MODULE

        config_path = str(resolve_config_path(config_path))
        if not Path(config_path).exists():
            return {
                "status": "failed",
                "valid_error_rate": None,
                "error": f"Config not found: {config_path}",
            }

        data_fraction = None
        checkpoint_selection = "legacy"
        continuation = {}
        prepared_data = None
        training_control = None
        selection_policy = None
        selection_seed = 2025
        augmentation_policy = "recipe"
        expected_loader = None
        expected_manifest = None
        optimizer_updates = None
        adaptation = None
        if isinstance(overrides, dict):
            normalized_overrides, run_opts = _runtime_options_from_overrides(overrides)
            data_fraction = normalized_overrides.pop("_hpo_data_fraction", None)
            checkpoint_selection = normalized_overrides.pop("_hpo_checkpoint_selection", "legacy")
            continuation = normalized_overrides.pop("_hpo_continuation", {})
            prepared_data = normalized_overrides.pop("_prepared_data", None)
            selection_policy = normalized_overrides.pop("_training_data_policy", None)
            selection_seed = normalized_overrides.pop("_data_selection_seed", 2025)
            augmentation_policy = normalized_overrides.pop("_augmentation_policy", "recipe")
            expected_loader = normalized_overrides.pop("_expected_loader_sha256", None)
            expected_manifest = normalized_overrides.pop("_expected_train_manifest", None)
            optimizer_updates = normalized_overrides.pop("_required_optimizer_updates", None)
            training_control = normalized_overrides.pop("_hpo_training_control", None)
            adaptation = normalized_overrides.pop("_model_adaptation", None)
            if prepared_data:
                from agent.data_processing.preparation import prepared_training_overrides
                normalized_overrides.update(prepared_training_overrides(prepared_data))
                if selection_policy is not None and expected_manifest is None:
                    path = Path(normalized_overrides["train_annotation"])
                    expected_manifest = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            normalized_overrides.pop("_hpo_max_duration_seconds", None)
        elif isinstance(overrides, list):
            normalized_overrides = overrides
            run_opts = {}
        else:
            normalized_overrides = []
            run_opts = {}
        run_opts, distributed_runtime = _distributed_runtime_from_run_opts(run_opts)
        run_opts = _resolve_run_opts(torch, run_opts)
        print(f"SR-agent SpeechBrain training run_opts: {run_opts}", flush=True)
        if optimizer_updates is not None:
            run_opts["optimizer_step_limit"] = optimizer_updates

        torch.backends.cudnn.benchmark = True
        sb.utils.distributed.ddp_init_group(run_opts)

        inferred_speaker_count = _bind_training_speaker_count(
            config_path, normalized_overrides
        )
        if inferred_speaker_count is not None:
            print(
                "SR-agent inferred training speaker count: "
                f"{inferred_speaker_count} (binding out_n_neurons)",
                flush=True,
            )
        hparams, err = _load_hyperpyyaml_config(config_path, normalized_overrides)
        if err:
            return {"status": "failed", "valid_error_rate": None, "error": err}
        hparams["hpo_checkpoint_selection"] = checkpoint_selection
        hparams["hpo_training_control"] = training_control
        adaptation_evidence = None
        if adaptation is not None:
            from agent.models.adaptation import initialize_training
            adaptation_evidence = initialize_training(hparams, adaptation)
        _apply_distributed_batch_size(hparams, distributed_runtime)

        data_folder = hparams.get("data_folder")
        if not data_folder or data_folder == "!PLACEHOLDER":
            data_folder = str(resolve_data_path())
            hparams["data_folder"] = data_folder
        else:
            hparams["data_folder"] = str(resolve_data_path(data_folder))

        for key in ("output_folder", "save_folder", "train_log"):
            resolved = resolve_config_value_path(hparams.get(key))
            if resolved is not None:
                hparams[key] = str(resolved)

        if not prepared_data:
            splits = ["train", "dev"]
            required_files = _required_prep_files(splits, hparams["verification_file"])

            def prepare_cached_inputs() -> None:
                cache_result = _prepare_cached_data(
                    "train",
                    hparams,
                    splits,
                    hparams["sentence_len"],
                    hparams.get("random_chunk", False),
                )
                if cache_result.get("status") == "success":
                    _link_from_cache(
                        Path(cache_result["save_folder"]),
                        Path(hparams["save_folder"]),
                        required_files,
                    )
                elif hparams.get("prep_cache_root"):
                    raise RuntimeError(
                        f"isolated data preparation failed: {cache_result.get('error')}"
                    )

            if distributed_runtime["enabled"]:
                sb.utils.distributed.run_on_main(prepare_cached_inputs)
            else:
                prepare_cached_inputs()
            if all((Path(hparams["save_folder"]) / name).exists() for name in required_files):
                hparams["skip_prep"] = True

            veri_file_path = os.path.join(
                hparams["save_folder"], os.path.basename(hparams["verification_file"])
            )
            if not Path(veri_file_path).exists():
                if distributed_runtime["enabled"]:
                    def download_verification_file() -> None:
                        recipe.download_file(
                            hparams["verification_file"], veri_file_path
                        )

                    sb.utils.distributed.run_on_main(download_verification_file)
                else:
                    recipe.download_file(hparams["verification_file"], veri_file_path)

            if not hparams.get("skip_prep", False):
                preparation_kwargs = {
                    "data_folder": hparams["data_folder"],
                    "save_folder": hparams["save_folder"],
                    "verification_pairs_file": veri_file_path,
                    "splits": splits,
                    "split_ratio": hparams["split_ratio"],
                    "seg_dur": hparams["sentence_len"],
                    "random_segment": hparams.get("random_chunk", False),
                    "amp_th": hparams.get("amp_th", 5e-4),
                    "split_speaker": hparams.get("split_speaker", False),
                    "skip_prep": hparams["skip_prep"],
                }
                if hparams.get("split_unit") is not None:
                    preparation_kwargs["split_unit"] = hparams["split_unit"]
                if distributed_runtime["enabled"]:
                    sb.utils.distributed.run_on_main(
                        prepare_module.prepare_voxceleb,
                        kwargs=preparation_kwargs,
                    )
                else:
                    prepare_module.prepare_voxceleb(**preparation_kwargs)

        if expected_manifest:
            path = Path(hparams["train_annotation"])
            if (path.resolve() != Path(expected_manifest["path"]).resolve()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected_manifest["sha256"]):
                raise ValueError("training loader/manifest mismatch with published training annotation")
        configured_speaker_count = hparams.get("out_n_neurons")
        if configured_speaker_count is not None:
            actual_speaker_count = _training_annotation_speaker_count(
                hparams["train_annotation"]
            )
            if int(configured_speaker_count) != actual_speaker_count:
                raise ValueError(
                    "out_n_neurons does not match the prepared training "
                    f"speaker count: configured={configured_speaker_count}, "
                    f"train.csv={actual_speaker_count}"
                )
        else:
            actual_speaker_count = inferred_speaker_count

        if augmentation_policy in {"noise", "reverb"}:
            from speechbrain.augment.augmenter import Augmenter
            hparams["wav_augment"] = Augmenter(concat_original=True,
                augmentations=[hparams[f"add_{augmentation_policy}"]])
        elif augmentation_policy != "recipe":
            raise ValueError(f"unknown augmentation policy: {augmentation_policy}")
        _prepare_augmentation_inputs(sb, hparams)

        train_data, valid_data, _ = recipe.dataio_prep(hparams)
        selection = None
        if selection_policy is not None:
            from agent.data_processing.training_selection import training_selection
            from torch.utils.data import Subset

            indices, selection = training_selection(
                train_data, hparams["train_annotation"], hparams["data_folder"],
                selection_policy, selection_seed, float(data_fraction) if data_fraction is not None else 1.0,
                hparams["output_folder"] if distributed_runtime["rank"] == 0 else None,
            )
            if len(indices) < len(train_data):
                train_data = Subset(train_data, indices)
        elif data_fraction is not None and float(data_fraction) < 1.0:
            from torch.utils.data import Subset

            sample_count = max(1, int(len(train_data) * float(data_fraction)))
            train_data = Subset(train_data, range(sample_count))

        if expected_loader and (not selection or selection["loader_sha256"] != expected_loader):
            raise ValueError("training loader/manifest mismatch with confirmed search candidate")

        # SpeechBrain's helper already restricts filesystem writes to rank 0
        # and contains its own DDP barrier. Every rank must call it exactly once.
        sb.core.create_experiment_directory(
            experiment_directory=hparams["output_folder"],
            hyperparams_to_save=config_path,
            overrides=normalized_overrides,
        )

        if continuation:
            from .continuation_state import semantic_signature, bind_continuation
            signature = semantic_signature(config_path, normalized_overrides, hparams,
                {**distributed_runtime, "precision": run_opts.get("precision", "fp32")}, data_fraction)
            if selection:
                signature["loader_sha256"] = selection["loader_sha256"]
            if augmentation_policy != "recipe":
                signature["augmentation_policy"] = augmentation_policy
            if optimizer_updates is not None:
                signature["optimizer_updates"] = optimizer_updates
            if adaptation is not None:
                signature["model_adaptation"] = adaptation
            bind_continuation(hparams, continuation, signature)
        speaker_brain = recipe.SpeakerBrain(
            modules=hparams["modules"],
            opt_class=hparams["opt_class"],
            hparams=hparams,
            run_opts=run_opts,
            checkpointer=hparams["checkpointer"],
        )

        dataloader_options = recipe.with_padded_batch(hparams["dataloader_options"])
        speaker_brain.fit(
            speaker_brain.hparams.epoch_counter,
            train_data,
            valid_data,
            train_loader_kwargs=dataloader_options,
            valid_loader_kwargs=dataloader_options,
            progressbar=progressbar_enabled(run_opts),
        )

        if optimizer_updates is not None and speaker_brain.optimizer_step != optimizer_updates:
            raise ValueError(f"incomplete optimizer update budget: {speaker_brain.optimizer_step}/{optimizer_updates}")
        train_log_path = hparams.get("train_log")
        if train_log_path:
            log_path = Path(str(train_log_path))
        else:
            log_path = Path(hparams["output_folder"]) / "train_log.txt"

        valid_error_rate = (
            _extract_best_valid_error_rate(log_path)
            if distributed_runtime["rank"] == 0 else None
        )

        from .training_observation import scheduler_snapshot

        return {
            "status": "success",
            "valid_error_rate": valid_error_rate,
            "error": None,
            "runtime": {
                **_device_runtime(torch, run_opts),
                "ddp": distributed_runtime,
                "global_batch_size": hparams.get("global_batch_size"),
                "batch_size_per_device": hparams.get("batch_size_per_device"),
                "training_speaker_count": actual_speaker_count,
                **({"model_adaptation": adaptation_evidence} if adaptation_evidence else {}),
                **({"training_selection": selection} if selection else {}),
                **({"prepared_protocol_sha256": prepared_data["protocol_sha256"]} if prepared_data else {}),
                "training_recipe": {"optimizer_updates": getattr(speaker_brain, "optimizer_step", None),
                    "sentence_len": hparams.get("sentence_len"),
                    "augmentation_policy": augmentation_policy, "step_size": hparams.get("step_size"),
                    "seed": hparams.get("seed"), "lr": hparams.get("lr"), "margin": hparams.get("margin"),
                    "weight_decay": hparams.get("weight_decay")},
                "final_learning_rate_schedule": scheduler_snapshot(hparams["lr_annealing"]),
                "checkpoint_selection": checkpoint_selection,
                "training_control": getattr(speaker_brain, "hpo_training_decision", {}),
                "continuation": hparams.get("hpo_continuation", {}),
                "training_manifests": {key: {"path": str(hparams[key]), "sha256": __import__("hashlib").sha256(Path(hparams[key]).read_bytes()).hexdigest()}
                    for key in ("train_annotation", "valid_annotation")},
                "resume_manifest": (
                    json.loads((Path(hparams["output_folder"]) / "continuation_latest.json").read_text(encoding="utf-8"))["manifest"]
                    if (Path(hparams["output_folder"]) / "continuation_latest.json").is_file() else None),
            },
        }
    except Exception as exc:
        return {
            "status": "failed",
            "valid_error_rate": None,
            "error": _format_exception(exc),
        }


__all__ = ["run_training", "run_data_prep", "run_evaluation"]
