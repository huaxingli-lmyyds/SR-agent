"""Inspect or prepare a labelled speaker corpus through the shared data pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.data_processing.preparation import (
    PreparationOptions,
    inspect_preparation,
    prepare_audio,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", required=True)
    parser.add_argument("--options", type=Path, help="JSON file containing preparation options")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.inspect_only and args.output_dir is None:
        parser.error("--output-dir is required for preparation")
    try:
        settings = json.loads(args.options.read_text(encoding="utf-8-sig")) if args.options else {}
        options = PreparationOptions.from_dict(settings)
        inspection = inspect_preparation(args.data_folder, options)
        print(json.dumps({"inspection": inspection}, ensure_ascii=False, indent=2), flush=True)
        if not args.inspect_only:
            prepared = prepare_audio(args.data_folder, args.output_dir, options)
            print(json.dumps({"prepared_data": prepared}, ensure_ascii=False, indent=2), flush=True)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
