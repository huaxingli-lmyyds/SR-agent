#!/usr/bin/env python3
"""Describe and validate a local ECAPA inference artifact without training."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--overlap-check", choices=("unknown", "disjoint", "overlap"), default="unknown")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from agent.core.experiment_plan import file_fingerprint
    from agent.models.adaptation import (
        inference_spec,
        load_initialization,
        validate_adaptation,
    )
    from agent.runners.speechbrain_backend import _load_hyperpyyaml_config
    from agent.utils.atomic_json import write_json_atomic

    output = Path(args.output).resolve()
    if output.exists():
        parser.error("output already exists; choose a new artifact manifest path")
    hparams, error = _load_hyperpyyaml_config(str(Path(args.verification_config).resolve()),
        {"output_folder": str(output.parent / "artifact_validation"), "data_folder": str(output.parent)})
    if error:
        parser.error(error)
    checkpoint = Path(args.checkpoint).resolve()
    artifact = {"schema_version": 1, "model_family": "ecapa_tdnn", "source": args.source,
        "overlap_check": args.overlap_check, "inference_spec": inference_spec(hparams),
        "files": {name: {"path": str(path), "sha256": file_fingerprint(path)}
                  for name, path in (("embedding_model", checkpoint / "embedding_model.ckpt"),
                                     ("normalizer", checkpoint / "normalizer.ckpt")) if path.is_file()}}
    validate_adaptation({"mode": "pretrained_eval", "initialization": artifact})
    load_initialization(hparams, artifact)
    write_json_atomic(output, artifact, allow_nan=False)
    print(json.dumps({"artifact_manifest": str(output), "overlap_check": args.overlap_check}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
