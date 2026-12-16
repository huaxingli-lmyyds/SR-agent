"""One frozen GPU choice per benchmark. Hardware selection never consumes test scores."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median

from agent.core.experiment_plan import fingerprint
from agent.utils.atomic_json import write_json_atomic


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference_count(options):
    from agent.runners.speechbrain_distributed import parse_ddp_devices
    devices = parse_ddp_devices(options.get("ddp_devices"))
    require(devices != "auto", "set an explicit reference device count in the base profile")
    return len(devices or [0])


def configure(base, count):
    config = deepcopy(base)
    spec = config["automl"]
    batch = spec["training"]["parameters"]["batch_size"]
    require(type(count) is int and count >= 1 and batch % count == 0,
            f"need a positive GPU count dividing global batch {batch}")
    opts = spec["runtime_options"]
    require(opts.get("batch_size_semantics", "global") == "global", "expected global batch")
    # Keep both the original per-training GPU-second ceiling and the total caps.
    limits = spec["stage_limits"]
    old = limits["training_seconds"]
    limits["training_seconds"] = min(old, old * reference_count(opts) // count)
    require(limits["training_seconds"] > 0, "invalid per-stage ceiling")
    opts.pop("distributed_world_size", None)
    opts.pop("ddp_plan", None)
    opts["device"] = "cuda:0"
    if count == 1:
        for key in ("ddp_devices", "distributed_backend", "batch_size_semantics"):
            opts.pop(key, None)
    else:
        opts.update(ddp_devices=list(range(count)), batch_size_semantics="global")
    return config


def profiles(base, roots, devices):
    """Use measured training wall time from the same full-finetune/full-data probe."""
    spec = base["automl"]
    require(spec.get("prepared_data"), "GPU calibration requires shared prepared_data")
    protocol = sha256((Path(spec["prepared_data"]) / "prepared_protocol.json").read_bytes()).hexdigest()
    weights = read(base["initialization_manifest"])["files"]
    train_hash = sha256(Path(base["train_config"]).read_bytes()).hexdigest()
    rows = defaultdict(list)
    rejected = {}
    for root in dict.fromkeys(x.resolve() for x in roots):
        meta = read(root / "run.json")
        require(meta["runner"] == "speechbrain" and meta["train_config_sha256"] == train_hash,
                f"training profile mismatch: {root}")
        previous = meta["specification"]
        require(previous["initialization"]["files"] == weights, f"model mismatch: {root}")
        require(all(previous["training"].get(k) == spec["training"].get(k)
                    for k in ("parameters", "epochs", "optimizer_updates")), f"training settings or seed mismatch: {root}")
        require(previous["runtime_options"]["precision"] == spec["runtime_options"]["precision"],
                f"precision mismatch: {root}")
        folder = root / "actions" / "search_full_finetune_full"
        stage = read(folder / "training_raw.json")
        require(stage["raw"]["status"] == "success" and read(folder / "result.json")["status"] == "success",
                f"need successful full_finetune_full calibration: {root}")
        data = stage["raw"]["runtime"]
        n = data["ddp"]["world_size"]
        require(data["prepared_protocol_sha256"] == protocol and
                data["global_batch_size"] == spec["training"]["parameters"]["batch_size"] and
                data["training_recipe"]["optimizer_updates"] == spec["training"]["optimizer_updates"] and
                data["model_adaptation"]["mode"] == "full_finetune", f"calibration mismatch: {root}")
        seconds = stage["seconds"]
        require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, "invalid timing")
        if n > len(devices) or any(d != data["device_name"] for d in devices[:n]):
            rejected[str(root)] = "device count or model unavailable"
            continue
        rows[n].append(seconds)
    candidates = []
    for n, v in sorted(rows.items()):
        width = spec["training"].get("hpo", {}).get("gpus_per_trial")
        if width and (n < width or n == 1):
            rejected[f"{n} GPUs"] = "insufficient DDP pool for requested HPO partition"
            continue
        limit = configure(base, n)["automl"]["stage_limits"]["training_seconds"]
        if max(v) * 1.2 > limit:
            rejected[f"{n} GPUs"] = "insufficient training time margin"
            continue
        candidates.append({"gpus": n, "observations": len(v), "seconds": median(v),
                           "gpu_hours": n * median(v) / 3600, "slowest_seconds": max(v)})
    require(candidates, f"no eligible measurements: {rejected}")
    return candidates, rejected


def choose(candidates, goal, advisor=None):
    best = min(candidates, key=lambda item: (item[goal], item["gpus"]))
    if len(candidates) == 1:
        return {"gpus": best["gpus"], "source": "only_feasible_choice"}
    if not advisor:
        return {"gpus": best["gpus"], "source": "rule"}
    def validate(reply):
        require(isinstance(reply, dict) and set(reply) == {"gpus", "reason"} and
                type(reply["gpus"]) is int and reply["gpus"] in {x["gpus"] for x in candidates} and
                isinstance(reply["reason"], str) and 0 < len(reply["reason"].strip()) <= 500,
                "invalid GPU decision")
    task = {"task": "Select one measured GPU count for the whole ECAPA benchmark. Minimize the stated "
            "objective. Consider timing variability and observation count. Do not assume accuracy gains. "
            "Return only JSON with gpus (an offered integer) and reason (under 500 characters).",
            "minimize": goal, "full_finetune_training_profiles": candidates}
    try:
        reply = advisor(json.dumps(task, allow_nan=False), validator=validate)
        validate(reply)
        return {**reply, "source": "agent"}
    except Exception as exc:
        return {"gpus": best["gpus"], "source": "rule_fallback", "error_type": type(exc).__name__}


def select_resources(config, output, *, selector, goal, roots, resume, controller_factory=None):
    """Persist the decision separately from the jobs and reuse it on resume."""
    import torch
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    require(devices, "no visible CUDA devices")
    require(bool(roots) == (selector in {"agent", "rule"}), "only rule/agent require --gpu-profiles")
    binding = fingerprint({"base": config, "selector": selector, "goal": goal,
                           "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                           "profiles": [str(p.resolve()) for p in roots], "devices": devices})
    path = Path(output) / "gpu_selection.json"
    if resume:
        data = read(path)
        require(data["binding"] == binding, "GPU settings changed on resume")
        decision = data["decision"]
    else:
        require(not path.exists() and not (Path(output) / "benchmark.json").exists(),
                "choose a new output directory or use --resume")
        if selector in {"rule", "agent"}:
            candidates, skipped = profiles(config, roots, devices)
            if selector == "agent" and len(candidates) > 1:
                require(controller_factory is not None, "GPU agent requires a controller factory")
                controller = controller_factory(config_path=config["train_config"], model_name=config.get("model_name", "GLM-4.7"),
                    enable_llm_advisor=True, verbose=False, output_dir=str(Path(output) / "gpu_planner"))
                with controller._account_advisor_calls(Path(output) / "gpu_advisor_costs.json"):
                    decision = choose(candidates, goal, controller._request_json_advice)
            else:
                decision = choose(candidates, goal)
            decision.update(goal=goal, measurements=candidates, skipped=skipped)
        else:
            count = len(devices) if selector == "visible" else int(selector)
            decision = {"gpus": count, "source": selector}
    require(decision["gpus"] <= len(devices), "requested GPU count exceeds visible devices")
    selected = configure(config, decision["gpus"])
    if not resume:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, {"binding": binding, "decision": decision, "devices": devices,
                                "stage_limits": selected["automl"]["stage_limits"]}, allow_nan=False)
    return selected
