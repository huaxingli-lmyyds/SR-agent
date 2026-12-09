"""Prepare labelled raw speech as a portable, frozen verification protocol."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from io import BytesIO
from math import fsum, gcd, isfinite
from pathlib import Path
import random
import tempfile
from uuid import uuid4

from filelock import FileLock
from agent.core.deadlines import remaining_wall_seconds
from agent.utils.atomic_json import publish_path

from .contracts import DataOperationResult, OperationImpact


@dataclass(frozen=True)
class PreparationOptions:
    seed: int = 0
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    dev_fraction: float = 0.2
    sample_rate: int = 16000
    min_duration_seconds: float = 0.1
    labels_csv: str | None = None
    audio_subdir: str | None = None
    path_column: str = "path"
    speaker_column: str = "speaker_id"
    session_column: str = "session_id"
    split_column: str = "split"
    dev_split_unit: str = "session"
    cross_session_positive_pairs: bool = False

    def __post_init__(self):
        for name in ("labels_csv", "audio_subdir"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty path string")
        columns = [self.path_column, self.speaker_column, self.session_column, self.split_column]
        if any(not isinstance(value, str) or not value.strip() for value in columns) or len(set(columns)) != 4:
            raise ValueError("manifest column names must be nonempty and distinct")
        if not isinstance(self.dev_split_unit, str) or self.dev_split_unit not in {"session", "utterance"}:
            raise ValueError("dev_split_unit must be session or utterance")
        if not isinstance(self.cross_session_positive_pairs, bool):
            raise ValueError("cross_session_positive_pairs must be boolean")
        for name in ("seed", "sample_rate"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < (1 if name == "sample_rate" else 0)
            ):
                raise ValueError(f"{name} must be a valid integer")
        for name in ("validation_fraction", "test_fraction", "dev_fraction"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 < value < 1
            ):
                raise ValueError(f"{name} must be between 0 and 1")
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError(
                "validation and test fractions must leave training speakers"
            )
        if (
            isinstance(self.min_duration_seconds, bool)
            or not isinstance(self.min_duration_seconds, (int, float))
            or not isfinite(self.min_duration_seconds)
            or self.min_duration_seconds <= 0
        ):
            raise ValueError("min_duration_seconds must be finite and positive")

    @classmethod
    def from_dict(cls, values):
        if values is not None and not isinstance(values, dict):
            raise ValueError("preparation options must be an object")
        values = dict(values or {})
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"unknown preparation options: {sorted(unknown)}")
        return cls(**values)


def _inventory(source: Path, options: PreparationOptions):
    from .audio import AUDIO_EXTENSIONS

    source = Path(source).resolve()
    root = source / "wav" if (source / "wav").is_dir() else source
    if options.audio_subdir is not None:
        root = source / options.audio_subdir
    root = root.resolve()
    if not root.is_relative_to(source) or not root.is_dir():
        raise ValueError("audio_subdir must identify a directory within the dataset")
    rows = []
    if options.labels_csv:
        labels = Path(options.labels_csv).expanduser()
        if not labels.is_absolute():
            labels = source / labels
        with (
            labels.open(encoding="utf-8-sig", newline="") as stream
        ):
            reader = csv.DictReader(stream)
            if not {options.path_column, options.speaker_column} <= set(reader.fieldnames or []):
                raise ValueError(
                    f"labels_csv requires {options.path_column},{options.speaker_column} columns"
                )
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("labels_csv contains duplicate column names")
            for item in reader:
                remaining_wall_seconds()
                if None in item or any(value is None for value in item.values()):
                    raise ValueError(f"malformed labels_csv row at line {reader.line_num}")
                relative = Path(item[options.path_column].strip().replace("\\", "/"))
                if relative.is_absolute():
                    raise ValueError(
                        "label paths must be relative to the raw audio root"
                    )
                rows.append(
                    (
                        root / relative,
                        item[options.speaker_column].strip(),
                        item.get(options.session_column, "").strip() or "__unknown__",
                        _split_role(item.get(options.split_column)) if options.split_column in item else None,
                    )
                )
    else:
        for path in root.rglob("*"):
            remaining_wall_seconds()
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                parts = path.relative_to(root).parts
                if len(parts) < 2:
                    raise ValueError(
                        "raw audio needs speaker directories or a labels_csv; identities cannot be inferred from unlabelled audio"
                    )
                if parts[0].lower() in {"train", "dev", "valid", "validation", "test"}:
                    raise ValueError("split-prefixed audio directories require labels_csv with speaker and split columns")
                rows.append(
                    (path, parts[0], "/".join(parts[1:-1]) or "__unknown__", None)
                )
    if not rows:
        raise ValueError("no labelled audio files found")
    seen = set()
    result = []
    for path, speaker, session, split in rows:
        remaining_wall_seconds()
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()):
            raise ValueError("audio path escapes raw audio root")
        if not speaker or not session or resolved in seen:
            raise ValueError(
                "speaker/session labels must be nonempty and audio paths unique"
            )
        if (
            not resolved.is_file()
            or resolved.suffix.lower() not in AUDIO_EXTENSIONS
        ):
            raise ValueError(
                f"labelled audio file missing or unsupported: {path}"
            )
        seen.add(resolved)
        result.append(
            {
                "source": resolved,
                "relative": path.relative_to(root).as_posix(),
                "speaker": speaker,
                "session": session,
                "split": split,
            }
        )
    return sorted(result, key=lambda row: row["relative"])


def _split_role(value):
    aliases = {"train": "train", "dev": "dev", "validation": "hpo_validation",
               "hpo_validation": "hpo_validation", "test": "final_test", "final_test": "final_test"}
    role = aliases.get(str(value or "").strip().lower())
    if role is None:
        raise ValueError("split column requires train, dev, validation or test on every row")
    return role


def _group(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups


def _split(rows, options):
    rng = random.Random(options.seed)
    speakers = _group(rows, "speaker")
    splits = {"train": [], "dev": [], "hpo_validation": [], "final_test": []}
    if any(row.get("split") for row in rows):
        for row in rows:
            if row.get("split") not in splits:
                raise ValueError("explicit splits must cover every recording")
            splits[row["split"]].append(row)
    else:
        eligible = sorted(name for name, items in speakers.items()
                          if len(items) >= 2 and (not options.cross_session_positive_pairs
                                                 or len(_group(items, "session")) >= 2))
        # Reserve a speaker able to supply internal dev before allocating held-out identities.
        dev_eligible = sorted(name for name, items in speakers.items()
                              if len(_dev_groups(items, options)) >= 2)
        if not dev_eligible:
            raise ValueError("internal dev needs separate recording sessions; supply session_id or explicitly use dev_split_unit=utterance")
        eligible_set = set(eligible)
        training_only = [name for name in dev_eligible if name not in eligible_set]
        reserved = rng.choice(training_only or dev_eligible)
        eligible = [name for name in eligible if name != reserved]
        rng.shuffle(eligible)
        n_valid = max(2, round(len(speakers) * options.validation_fraction))
        n_test = max(2, round(len(speakers) * options.test_fraction))
        if len(eligible) < n_valid + n_test or len(speakers) - n_valid - n_test < 2:
            raise ValueError("speaker-disjoint splits need two training speakers and enough held-out speakers with multiple recordings; lower fractions or supply more eligible speakers")
        assignments = {name: "hpo_validation" for name in eligible[:n_valid]}
        assignments.update({name: "final_test" for name in eligible[n_valid:n_valid + n_test]})
        for name, items in sorted(speakers.items()):
            splits[assignments.get(name, "train")].extend(items)
    if not splits["dev"]:
        training = splits["train"]
        splits["train"] = []
        for _, items in sorted(_group(training, "speaker").items()):
            groups = _dev_groups(items, options)
            names = sorted(groups)
            rng.shuffle(names)
            count = min(len(names) - 1, max(1, round(len(names) * options.dev_fraction)))
            for index, name in enumerate(names):
                splits["dev" if index < count else "train"].extend(groups[name])
    _check_split_assignments(splits, options)
    return splits


def _dev_groups(rows, options):
    if options.dev_split_unit == "session":
        return _group(rows, "session")
    return {(row.get("utterance") or row["relative"]): [row] for row in rows}


def _check_split_assignments(splits, options):
    speakers = {role: set(_group(rows, "speaker")) for role, rows in splits.items()}
    if any(not rows for rows in splits.values()) or len(speakers["train"]) < 2:
        raise ValueError("all four splits must be nonempty with at least two training speakers; internal dev needs separate recording sessions or explicit dev_split_unit=utterance")
    if (not speakers["dev"] <= speakers["train"]
            or speakers["train"] & (speakers["hpo_validation"] | speakers["final_test"])
            or speakers["hpo_validation"] & speakers["final_test"]):
        raise ValueError("split speaker overlap: dev must use training identities and held-out speakers must be disjoint")
    if options.dev_split_unit == "session":
        train_sessions = {(row["speaker"], row["session"]) for row in splits["train"]}
        if train_sessions & {(row["speaker"], row["session"]) for row in splits["dev"]}:
            raise ValueError("train/dev recording sessions overlap")
    for role in ("hpo_validation", "final_test"):
        groups = _group(splits[role], "speaker")
        if len(groups) < 2 or any(len(items) < 2 for items in groups.values()):
            raise ValueError(f"{role} needs at least two speakers, each with two recordings")
        if options.cross_session_positive_pairs and any(len(_group(items, "session")) < 2 for items in groups.values()):
            raise ValueError(f"{role} needs multiple sessions per speaker for cross-session pairs")


def inspect_preparation(source, options=None):
    """Check labels and split feasibility without decoding or publishing audio."""
    options = options if isinstance(options, PreparationOptions) else PreparationOptions.from_dict(options)
    rows = _inventory(Path(source), options)
    splits = _split(rows, options)
    return {
        "inspection_scope": "labels_and_paths_before_audio_validation",
        "split_source": "manifest" if any(row["split"] for row in rows) else "seeded_speaker_split",
        "dev_split_unit": options.dev_split_unit,
        "recordings": len(rows),
        "speakers": len(_group(rows, "speaker")),
        "unknown_session_recordings": sum(row["session"] == "__unknown__" for row in rows),
        "splits": _split_statistics(splits),
    }


def _split_statistics(splits):
    return {
        role: {
            "recordings": len(rows),
            "speakers": len(_group(rows, "speaker")),
            "sessions": len({(row["speaker"], row["session"]) for row in rows}),
            "duration_seconds": (
                fsum(row["duration"] for row in rows)
                if all("duration" in row for row in rows) else None
            ),
        }
        for role, rows in splits.items()
    }


def _pairs(rows, *, cross_session=False):
    """Linear-size protocol with both classes and every held-out recording represented."""
    speakers = _group(rows, "speaker")
    names = sorted(speakers)
    lines = []
    for index, name in enumerate(names):
        own = sorted(speakers[name], key=lambda row: row["utterance"])
        other = sorted(
            speakers[names[(index + 1) % len(names)]],
            key=lambda row: row["utterance"],
        )
        sessions = _group(own, "session")
        session_names = sorted(sessions)
        next_sessions = {name: sessions[session_names[(i + 1) % len(session_names)]]
                         for i, name in enumerate(session_names)}
        for offset, row in enumerate(own):
            positives = next_sessions[row["session"]] if cross_session else own
            positive = positives[(offset + 1) % len(positives)]
            lines.append(
                f"1 {row['utterance']} {positive['utterance']}"
            )
            lines.append(
                f"0 {row['utterance']} {other[offset % len(other)]['utterance']}"
            )
    # Two-utterance positive pairs otherwise occur in both directions.
    unique = {}
    for line in lines:
        label, left, right = line.split()
        key = (label, *sorted((left, right)))
        unique.setdefault(key, line)
    return list(unique.values())


def prepare_audio(source, output, options=None, *, inventory=None):
    """Never modify source audio; publish only a complete derived directory."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    source, output = Path(source).resolve(), Path(output).resolve()
    options = (
        options
        if isinstance(options, PreparationOptions)
        else PreparationOptions.from_dict(options)
    )
    if (
        output == source
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("prepared output must be separate from raw audio")
    if output.exists():
        raise ValueError(
            "prepared output already exists; use a new dataset version directory"
        )
    if inventory is None:
        inventory = _inventory(source, options)
    _split(inventory, options)  # Reject incompatible labels before decoding the corpus.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".prepare-", dir=output.parent
    ) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        retained, rejected, digests = [], [], {}
        for item in inventory:
            remaining_wall_seconds()
            audio_source = item["source"]
            if "source_sha256" in item:
                content = audio_source.read_bytes()
                if sha256(content).hexdigest() != item["source_sha256"]:
                    raise ValueError(f"source audio changed during preparation: {item['relative']}")
                audio_source = BytesIO(content)
            try:
                audio, rate = sf.read(
                    audio_source, dtype="float32", always_2d=True
                )
                if (
                    not np.isfinite(audio).all()
                    or len(audio) / rate < options.min_duration_seconds
                ):
                    raise ValueError("nonfinite or too short audio")
                audio = audio.mean(axis=1)
                if rate != options.sample_rate:
                    divisor = gcd(rate, options.sample_rate)
                    audio = resample_poly(
                        audio, options.sample_rate // divisor, rate // divisor
                    )
                # Hash the actual published representation, also finding duplicate encodings.
                pcm = (np.clip(audio, -1, 1) * 32767).round().astype("<i2")
                digest = sha256(pcm.tobytes()).hexdigest()
            except (OSError, RuntimeError, ValueError) as exc:
                # libsndfile includes a BytesIO memory address in decoder errors.
                reason = "unreadable_audio" if isinstance(exc, sf.SoundFileError) else str(exc)
                rejected.append({"path": item["relative"], "reason": reason})
                continue
            if digest in digests:
                previous = digests[digest]
                if previous["speaker"] != item["speaker"]:
                    raise ValueError(
                        "identical audio has conflicting speaker labels"
                    )
                if previous.get("split") != item.get("split"):
                    raise ValueError("identical audio occurs across explicit splits")
                rejected.append(
                    {"path": item["relative"], "reason": "duplicate_audio"}
                )
                continue
            digests[digest] = item
            speaker = "id" + sha256(item["speaker"].encode()).hexdigest()[:16]
            session = sha256(item["session"].encode()).hexdigest()[:16]
            utterance = f"{speaker}/{session}/{digest}.wav"
            target = staging / "wav" / utterance
            target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, pcm, options.sample_rate, subtype="PCM_16")
            retained.append(
                {
                    "speaker": speaker,
                    "session": session,
                    "utterance": utterance,
                    "duration": len(pcm) / options.sample_rate,
                    "frames": len(pcm),
                    "source": item["relative"],
                    "source_label": item["speaker"],
                    "split": item.get("split"),
                    "sha256": sha256(target.read_bytes()).hexdigest(),
                }
            )
        if not retained:
            raise ValueError("no usable audio remains after validation")
        splits = _split(retained, options)
        for role, rows in splits.items():
            with (staging / f"{role}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["ID", "duration", "wav", "start", "stop", "spk_id"]
                )
                for row in sorted(rows, key=lambda row: row["utterance"]):
                    writer.writerow(
                        [
                            row["utterance"][:-4],
                            row["duration"],
                            "$data_root/wav/" + row["utterance"],
                            0,
                            row["frames"],
                            row["speaker"],
                        ]
                    )
        validation, final_test = (
            _pairs(splits["hpo_validation"], cross_session=options.cross_session_positive_pairs),
            _pairs(splits["final_test"], cross_session=options.cross_session_positive_pairs),
        )
        for name, lines in (
            ("validation_pairs.txt", validation),
            ("final_test_pairs.txt", final_test),
            ("training_exclusion_pairs.txt", validation + final_test),
        ):
            (staging / name).write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        files = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in staging.iterdir()
            if p.is_file()
        }
        protocol = {
            "schema_version": 1,
            "options": {
                k: v for k, v in asdict(options).items() if k != "labels_csv"
            },
            "files": files,
            "splits": {
                role: {
                    "samples": len(rows),
                    "speakers": len(_group(rows, "speaker")),
                }
                for role, rows in splits.items()
            },
            "audio": sorted(retained, key=lambda row: row["utterance"]),
            "rejected": rejected,
            "split_source": "manifest" if any(row.get("split") for row in retained) else "seeded_speaker_split",
            "split_statistics": _split_statistics(splits),
            "pair_counts": {
                role: {"positive": sum(line.startswith("1 ") for line in lines),
                       "negative": sum(line.startswith("0 ") for line in lines)}
                for role, lines in (("hpo_validation", validation), ("final_test", final_test))
            },
        }
        _validate_frozen_splits(staging, protocol)
        (staging / "prepared_protocol.json").write_text(
            json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        publish_path(staging, output, replace=False)
    return {
        "root": str(output),
        "protocol_sha256": sha256(
            (output / "prepared_protocol.json").read_bytes()
        ).hexdigest(),
        "sample_rate": options.sample_rate,
        "training_speaker_count": protocol["splits"]["train"]["speakers"],
        "rejected_count": len(rejected),
    }


def cached_preparation(source, cache, options):
    """Share fully published generations across tasks using the same raw inputs."""
    import numpy
    import scipy
    import soundfile

    source, cache = Path(source).resolve(), Path(cache).resolve()
    if cache.is_relative_to(source) or source.is_relative_to(cache):
        raise ValueError("preparation cache must be separate from raw audio")
    inventory = _inventory(source, options)
    # Increment the format version when normalization, splitting or pair generation changes.
    settings = {k: v for k, v in asdict(options).items() if k != "labels_csv"}
    protocol = ["speaker_preparation_v2", str(source), settings, numpy.__version__,
                scipy.__version__, soundfile.__version__, soundfile.__libsndfile_version__]
    key = sha256(json.dumps(protocol, sort_keys=True).encode())
    for item in inventory:
        remaining_wall_seconds()
        digest = sha256()
        with item["source"].open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                remaining_wall_seconds()
                digest.update(chunk)
        item["source_sha256"] = digest.hexdigest()
        key.update(json.dumps([item[k] for k in ("relative", "speaker", "session", "split", "source_sha256")]).encode())
    entry = cache / key.hexdigest()
    entry.mkdir(parents=True, exist_ok=True)
    index = entry / "published.json"
    pending = entry / ".building"
    timeout = remaining_wall_seconds()
    with FileLock(str(entry / ".prepare.lock"), timeout=timeout if timeout is not None else -1):
        remaining_wall_seconds()
        if index.is_file():
            try:
                reference = json.loads(index.read_bytes())
                if Path(reference["root"]).resolve().parent != entry:
                    raise ValueError("cached dataset belongs to another entry")
                validate_prepared_data(reference, verify_audio=True)
                pending.unlink(missing_ok=True)
                return reference, True
            except (ValueError, OSError, KeyError, TypeError):
                # Existing HPO runs may still hold the old generation's path.
                pass
        generation = pending.read_text(encoding="ascii") if pending.exists() else ""
        if len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
            generation = uuid4().hex
        output = entry / generation
        reference = None
        if output.exists():
            try:
                reference = prepared_data_reference(output, verify_audio=True)
            except (ValueError, OSError, KeyError, TypeError):
                output = entry / uuid4().hex
        recovered = reference is not None
        if not recovered:
            pending.write_text(output.name, encoding="ascii")
            reference = prepare_audio(source, output, options, inventory=inventory)
        temporary = entry / ".published.tmp"
        temporary.write_text(json.dumps(reference), encoding="utf-8")
        temporary.replace(index)
        pending.unlink()
        return reference, recovered


class PrepareAudioProcessor:
    operation_name = "prepare_speaker_dataset"
    advisor_allowed = False
    supported_data_types = {"audio"}
    parameter_schema = {
        name: {"advisor_allowed": False, "default": field.default}
        for name, field in PreparationOptions.__dataclass_fields__.items()
    }

    def validate(self, dataset, parameters):
        PreparationOptions.from_dict(
            {k: v for k, v in parameters.items() if not k.startswith("_")}
        )
        if dataset.task_type != "speaker_verification":
            raise ValueError(
                "speaker dataset preparation requires speaker_verification"
            )

    def preview(self, dataset, parameters):
        # Normalization may rewrite all samples. A bounded scan cannot prove size.
        return OperationImpact(
            self.operation_name,
            creates_new_version=True,
            details={"scan_complete": False},
        )

    def execute(self, dataset, parameters):
        options = PreparationOptions.from_dict({k: v for k, v in parameters.items() if not k.startswith("_")})
        cache = parameters.get("_preparation_cache")
        if cache:
            prepared, reused = cached_preparation(dataset.source_uri, cache, options)
        else:
            prepared = prepare_audio(dataset.source_uri, parameters["_output_uri"], options)
            reused = False
        return DataOperationResult(
            status="success",
            operation=self.operation_name,
            output_dataset_uri=prepared["root"],
            consumer_ready=True,
            artifacts=[
                {
                    "type": "data_protocol",
                    "path": str(
                        Path(prepared["root"]) / "prepared_protocol.json"
                    ),
                }
            ],
            details={"prepared_data": prepared, "cache_reused": reused},
        )


def _validate_frozen_splits(root, protocol):
    inventory = {row["utterance"]: row for row in protocol["audio"]}
    if not inventory or len(inventory) != len(protocol["audio"]):
        raise ValueError("prepared data requires a nonempty unique audio inventory")
    seen, speakers, roles, split_rows = set(), {}, {}, {}
    for role in ("train", "dev", "hpo_validation", "final_test"):
        members, identities = set(), set()
        with (root / f"{role}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                utterance = row["ID"] + ".wav"
                item = inventory.get(utterance)
                if (item is None or row["wav"] != "$data_root/wav/" + utterance
                        or item["speaker"] != row["spk_id"] or utterance.split("/")[0] != row["spk_id"]):
                    raise ValueError(f"prepared {role} CSV conflicts with the audio inventory")
                if utterance in seen:
                    raise ValueError("prepared split manifests contain a repeated recording")
                if (int(row["start"]) != 0 or int(row["stop"]) != item["frames"]
                        or not isfinite(float(row["duration"]))
                        or abs(float(row["duration"]) - item["duration"]) > 1e-8):
                    raise ValueError(f"prepared {role} CSV duration or frame bounds conflict with inventory")
                requested_role = item.get("split")
                if requested_role and requested_role != role and (requested_role, role) != ("train", "dev"):
                    raise ValueError("prepared split differs from its manifest assignment")
                members.add(utterance)
                seen.add(utterance)
                identities.add(row["spk_id"])
        if not members or protocol["splits"][role] != {"speakers": len(identities), "samples": len(members)}:
            raise ValueError(f"prepared {role} CSV conflicts with split counts")
        roles[role], speakers[role] = members, identities
        split_rows[role] = [inventory[name] for name in sorted(members)]
    if seen != inventory.keys():
        raise ValueError("prepared split manifests omit inventoried recordings")
    if (not speakers["dev"] <= speakers["train"]
            or speakers["train"] & (speakers["hpo_validation"] | speakers["final_test"])
            or speakers["hpo_validation"] & speakers["final_test"]):
        raise ValueError("prepared training and held-out speaker assignments conflict")
    options = PreparationOptions.from_dict(protocol["options"])
    _check_split_assignments(split_rows, options)
    if "split_statistics" in protocol and protocol["split_statistics"] != _split_statistics(split_rows):
        raise ValueError("prepared split statistics conflict with manifests")
    for role, name in (("hpo_validation", "validation_pairs.txt"), ("final_test", "final_test_pairs.txt")):
        labels, pairs, covered = set(), set(), set()
        counts = {"positive": 0, "negative": 0}
        with (root / name).open(encoding="utf-8") as stream:
            for line in stream:
                label, left, right = line.split()
                if (left not in roles[role] or right not in roles[role] or left == right
                        or label != str(int(inventory[left]["speaker"] == inventory[right]["speaker"]))):
                    raise ValueError(f"{name} contains a pair outside its frozen role or an incorrect label")
                labels.add(label)
                counts["positive" if label == "1" else "negative"] += 1
                pair = tuple(sorted((left, right)))
                if pair in pairs:
                    raise ValueError(f"{name} contains a duplicate pair")
                pairs.add(pair)
                covered.update((left, right))
                if (label == "1" and options.cross_session_positive_pairs
                        and inventory[left]["session"] == inventory[right]["session"]):
                    raise ValueError(f"{name} contains a same-session positive pair")
        if labels != {"0", "1"}:
            raise ValueError(f"{name} needs genuine and impostor pairs")
        if covered != roles[role]:
            raise ValueError(f"{name} omits held-out recordings")
        if "pair_counts" in protocol and protocol["pair_counts"].get(role) != counts:
            raise ValueError(f"{name} conflicts with its recorded pair counts")
    excluded = set()
    with (root / "training_exclusion_pairs.txt").open(encoding="utf-8") as stream:
        for line in stream:
            _, left, right = line.split()
            excluded.update((left.split("/")[0], right.split("/")[0]))
    if not (speakers["hpo_validation"] | speakers["final_test"]) <= excluded or excluded & speakers["train"]:
        raise ValueError("prepared training exclusions conflict with frozen speaker assignments")


def validate_prepared_data(prepared, *, verify_audio=False):
    """Verify the published protocol before consuming its split assignments."""
    root = Path(prepared["root"]).resolve()
    path = root / "prepared_protocol.json"
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != prepared["protocol_sha256"]:
        raise ValueError("prepared data protocol changed")
    protocol = json.loads(contents)
    if protocol.get("schema_version") != 1:
        raise ValueError("unsupported prepared data protocol")
    expected_fields = {
        "sample_rate": protocol["options"]["sample_rate"],
        "training_speaker_count": protocol["splits"]["train"]["speakers"],
        "rejected_count": len(protocol.get("rejected", [])),
    }
    if any(k in prepared and prepared[k] != v for k, v in expected_fields.items()):
        raise ValueError("prepared data reference conflicts with frozen protocol")
    required = {"train.csv", "dev.csv", "hpo_validation.csv", "final_test.csv",
                "validation_pairs.txt", "final_test_pairs.txt", "training_exclusion_pairs.txt"}
    files = protocol.get("files")
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError("prepared data protocol lacks required manifest hashes")
    for name, expected in files.items():
        target = (root / name).resolve()
        if (
            not target.is_relative_to(root)
            or sha256(target.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"prepared data manifest changed: {name}")
    if verify_audio:
        _validate_frozen_splits(root, protocol)
        for row in protocol["audio"]:
            remaining_wall_seconds()
            target = (root / "wav" / row["utterance"]).resolve()
            if (
                not target.is_relative_to(root)
                or sha256(target.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError("prepared audio changed")
    return protocol


def prepared_data_reference(root, *, verify_audio=False):
    """Adopt an existing prepared directory while retaining its frozen splits."""
    root = Path(root).resolve()
    path = root / "prepared_protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    reference = {
        "root": str(root),
        "protocol_sha256": sha256(path.read_bytes()).hexdigest(),
        "sample_rate": protocol["options"]["sample_rate"],
        "training_speaker_count": protocol["splits"]["train"]["speakers"],
        "rejected_count": len(protocol.get("rejected", [])),
    }
    validate_prepared_data(reference, verify_audio=verify_audio)
    return reference


def prepared_training_overrides(prepared):
    protocol = validate_prepared_data(prepared)
    root = Path(prepared["root"]).resolve()
    return {
        "data_folder": str(root),
        "train_annotation": str(root / "train.csv"),
        "valid_annotation": str(root / "dev.csv"),
        "sample_rate": protocol["options"]["sample_rate"],
        "out_n_neurons": protocol["splits"]["train"]["speakers"],
        "skip_prep": True,
    }
