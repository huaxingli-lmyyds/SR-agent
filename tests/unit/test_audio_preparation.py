import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile as sf

from agent.data_processing.preparation import (
    PreparationOptions,
    cached_preparation,
    inspect_preparation,
    prepare_audio,
    prepared_data_reference,
    validate_prepared_data,
)
from agent.data_processing.workflow import DataProcessingWorkflow


def raw_audio(root, speakers=8):
    for speaker in range(speakers):
        for session in range(2):
            for utterance in range(2):
                path = (
                    root
                    / f"person{speaker}"
                    / f"session{session}"
                    / f"{utterance}.wav"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                t = np.arange(4000) / 8000
                signal = 0.2 * np.sin(
                    2
                    * np.pi
                    * (200 + speaker * 21 + session * 5 + utterance)
                    * t
                )
                sf.write(path, np.column_stack((signal, signal)), 8000)
    return root


def read_manifest(root, role):
    with (root / f"{role}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_concurrent_preparation_reuses_exact_inputs_and_replaces_damaged_generation(tmp_path):
    source = raw_audio(tmp_path / "raw")
    cache = tmp_path / "cache"
    options = PreparationOptions(seed=7)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: cached_preparation(source, cache, options), range(2)))
    first = results[0][0]
    assert results[1][0] == first
    assert sorted(reused for _, reused in results) == [False, True]

    target = next((Path(first["root"]) / "wav").rglob("*.wav"))
    target.write_bytes(b"corrupt")
    repaired, reused = cached_preparation(source, cache, options)
    assert not reused and repaired["root"] != first["root"]
    assert repaired["protocol_sha256"] == first["protocol_sha256"]
    assert target.read_bytes() == b"corrupt"
    changed_seed, reused = cached_preparation(source, cache, PreparationOptions(seed=8))
    assert not reused and changed_seed["root"] != repaired["root"]

    path = next(source.rglob("*.wav"))
    before = path.stat()
    audio, rate = sf.read(path)
    sf.write(path, -audio, rate)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    changed_audio, reused = cached_preparation(source, cache, options)
    assert not reused and changed_audio["protocol_sha256"] != repaired["protocol_sha256"]


def test_recover_published_audio_after_interrupted_cache_index(tmp_path, monkeypatch):
    source = raw_audio(tmp_path / "raw")
    cache = tmp_path / "cache"
    replace = Path.replace
    def interrupt(path, destination):
        if destination.name == "published.json":
            raise KeyboardInterrupt()
        return replace(path, destination)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            cached_preparation(source, cache, PreparationOptions())
    recovered, reused = cached_preparation(source, cache, PreparationOptions())
    assert reused and len(list(cache.rglob("prepared_protocol.json"))) == 1
    assert Path(recovered["root"]).is_dir()


def test_raw_audio_becomes_portable_reproducible_leak_free_protocol(tmp_path):
    source = raw_audio(tmp_path / "raw")
    before = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in source.rglob("*.wav")
    }
    first = prepare_audio(source, tmp_path / "prepared", {"seed": 17})
    second = prepare_audio(source, tmp_path / "repeated", {"seed": 17})
    assert first["protocol_sha256"] == second["protocol_sha256"]
    assert before == {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in source.rglob("*.wav")
    }
    root = Path(first["root"])
    roles = {
        role: read_manifest(root, role)
        for role in ("train", "dev", "hpo_validation", "final_test")
    }
    speakers = {
        role: {r["spk_id"] for r in rows} for role, rows in roles.items()
    }
    assert speakers["dev"] <= speakers["train"]
    assert not speakers["train"] & (
        speakers["hpo_validation"] | speakers["final_test"]
    )
    assert not speakers["hpo_validation"] & speakers["final_test"]
    groups = {
        role: {Path(r["wav"]).parent.as_posix() for r in rows}
        for role, rows in roles.items()
    }
    assert not groups["train"] & groups["dev"]
    for rows in roles.values():
        for row in rows:
            path = Path(row["wav"].replace("$data_root", str(root)))
            info = sf.info(path)
            assert info.samplerate == 16000 and info.channels == 1
    for name in ("validation_pairs.txt", "final_test_pairs.txt"):
        pairs = [
            line.split() for line in (root / name).read_text().splitlines()
        ]
        assert {row[0] for row in pairs} == {"0", "1"}
        for label, left, right in pairs:
            assert (root / "wav" / left).is_file() and (
                root / "wav" / right
            ).is_file()
            assert left != right
            assert (left.split("/")[0] == right.split("/")[0]) == (label == "1")
    moved = tmp_path / "moved"
    shutil.copytree(root, moved)
    validate_prepared_data({**first, "root": str(moved)}, verify_audio=True)
    (moved / "train.csv").write_text("changed")
    with pytest.raises(ValueError, match="manifest changed"):
        validate_prepared_data({**first, "root": str(moved)})


def test_raw_preparation_reaches_published_quality_gate(tmp_path):
    source = raw_audio(tmp_path / "raw")
    result = DataProcessingWorkflow().run(
        {
            "dataset_uri": str(source),
            "dataset_type": "audio",
            "task_type": "speaker_verification",
            "output_path": str(tmp_path / "records/version.json"),
            "requested_operations": [{"operation": "prepare_speaker_dataset"}],
        }
    )
    assert result["status"] == "success", result.get("error")
    version = result["published_version"]
    assert version["quality_decision"]["training_allowed"]
    assert version["prepared_data"]["root"] == version["consumer_uri"]
    validate_prepared_data(version["prepared_data"], verify_audio=True)
    reused = DataProcessingWorkflow().run(
        {
            "dataset_uri": version["consumer_uri"],
            "task_type": "speaker_verification",
            "output_path": str(tmp_path / "reuse/version.json"),
        }
    )
    assert reused["status"] == "success"
    assert (
        reused["published_version"]["prepared_data"] == version["prepared_data"]
    )
    with pytest.raises(ValueError, match="protected evaluation speakers"):
        DataProcessingWorkflow().run(
            {
                "dataset_uri": version["consumer_uri"],
                "task_type": "speaker_verification",
                "output_path": str(tmp_path / "resplit/version.json"),
                "requested_operations": [
                    {"operation": "prepare_speaker_dataset"}
                ],
            }
        )


def test_adoption_rejects_an_unsigned_training_manifest(tmp_path):
    root = tmp_path / "prepared"
    prepare_audio(raw_audio(tmp_path / "raw"), root)
    path = root / "prepared_protocol.json"
    protocol = json.loads(path.read_bytes())
    del protocol["files"]["train.csv"]
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="required manifest hashes"):
        prepared_data_reference(root)


def test_adoption_rejects_self_consistent_hashes_for_cross_split_pairs(tmp_path):
    root = tmp_path / "prepared"
    prepare_audio(raw_audio(tmp_path / "raw"), root)
    validation = root / "validation_pairs.txt"
    validation.write_bytes((root / "final_test_pairs.txt").read_bytes())
    path = root / "prepared_protocol.json"
    protocol = json.loads(path.read_bytes())
    protocol["files"][validation.name] = sha256(validation.read_bytes()).hexdigest()
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="outside its frozen role"):
        validate_prepared_data(prepared_data_reference(root), verify_audio=True)


def test_advisor_cannot_break_frozen_preparation_or_reuse_stale_feedback(
    tmp_path,
):
    from agent.data_processing.feedback import normalize_feedback

    source = raw_audio(tmp_path / "raw")
    workflow = DataProcessingWorkflow(
        strategy_advisor=lambda state: {
            "suggested_operations": [{"operation": "filter_by_duration"}],
        }
    )
    result = workflow.run(
        {
            "dataset_uri": str(source),
            "dataset_type": "audio",
            "task_type": "speaker_verification",
            "output_path": str(tmp_path / "records/version.json"),
            "requested_operations": [{"operation": "prepare_speaker_dataset"}],
        }
    )
    assert result["status"] == "success", result.get("error")
    assert (
        "frozen dataset preparation"
        in result["plan"]["rejected_operations"][0]["reason"]
    )
    prepared = result["published_version"]["prepared_data"]
    feedback = {
        "dataset_uri": prepared["root"],
        "protocol_sha256": prepared["protocol_sha256"],
        "study_id": "study1",
        "trial_count": 1,
        "evaluation_role": "hpo_validation",
    }
    assert (
        normalize_feedback(feedback, prepared["root"])["status"] == "accepted"
    )
    protocol = Path(prepared["root"]) / "prepared_protocol.json"
    protocol.write_text(
        protocol.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    assert (
        normalize_feedback(feedback, prepared["root"])["reason"]
        == "dataset_protocol_mismatch"
    )


def test_unlabelled_audio_and_conflicting_duplicate_labels_are_rejected(
    tmp_path,
):
    source = raw_audio(tmp_path / "raw")
    shutil.copyfile(
        source / "person0/session0/0.wav", source / "person1/session0/0.wav"
    )
    with pytest.raises(ValueError, match="conflicting speaker"):
        prepare_audio(source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    flat = tmp_path / "flat"
    flat.mkdir()
    shutil.copyfile(source / "person0/session0/0.wav", flat / "audio.wav")
    with pytest.raises(ValueError, match="identities cannot be inferred"):
        prepare_audio(flat, tmp_path / "unlabelled")


def test_label_manifest_cannot_escape_audio_root(tmp_path):
    source = raw_audio(tmp_path / "raw")
    labels = tmp_path / "labels.csv"
    labels.write_text("path,speaker_id\n../outside.wav,speaker1\n")
    with pytest.raises(ValueError, match="escapes raw audio"):
        prepare_audio(source, tmp_path / "bad", {"labels_csv": str(labels)})


def test_flat_audio_can_use_explicit_speaker_and_session_labels(tmp_path):
    original = raw_audio(tmp_path / "source")
    flat = tmp_path / "flat"
    flat.mkdir()
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "speaker_id", "session_id"])
        for index, path in enumerate(sorted(original.rglob("*.wav"))):
            name = f"recording{index}.wav"
            shutil.copyfile(path, flat / name)
            writer.writerow([name, path.parent.parent.name, path.parent.name])
    prepared = prepare_audio(
        flat, tmp_path / "prepared", {"labels_csv": str(labels)}
    )
    assert prepared["training_speaker_count"] == 4
    validate_prepared_data(prepared, verify_audio=True)


def labelled_options(source, *, sessions=True, roles=True):
    """Use non-VoxCeleb names and explicit split metadata."""
    manifest = source / "labels.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = ["recording", "person"]
        if sessions:
            columns.append("visit")
        if roles:
            columns.append("partition")
        writer.writerow(columns)
        for path in sorted((source / "speech").rglob("*.wav")):
            speaker = path.parent.parent.name
            role = {"person0": "validation", "person1": "validation",
                    "person2": "test", "person3": "test"}.get(speaker, "train")
            if speaker == "person4" and path.parent.name == "session1":
                role = "dev"
            row = [path.relative_to(source / "speech").as_posix(), speaker]
            if sessions:
                row.append(path.parent.name)
            if roles:
                row.append(role)
            writer.writerow(row)
    return {"audio_subdir": "speech", "labels_csv": "labels.csv",
            "path_column": "recording", "speaker_column": "person",
            "session_column": "visit", "split_column": "partition"}


def test_manifest_splits_custom_columns_and_cross_session_pairs_reach_workflow(tmp_path):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = labelled_options(source)
    options["cross_session_positive_pairs"] = True
    inspection = inspect_preparation(source, options)
    assert inspection["split_source"] == "manifest"
    assert inspection["splits"]["dev"]["recordings"] == 2
    assert inspection["splits"]["train"]["duration_seconds"] is None
    consulted = []
    workflow = DataProcessingWorkflow(strategy_advisor=lambda state: consulted.append(state) or {})
    result = workflow.run({"dataset_uri": str(source), "dataset_type": "audio",
        "task_type": "speaker_verification", "output_path": str(tmp_path / "version.json"),
        "requested_operations": [{"operation": "prepare_speaker_dataset", "parameters": options}]})
    assert result["status"] == "success", result.get("error")
    assert consulted[0]["profile"]["dataset"]["metadata"]["preparation_inspection"] == inspection
    reference = result["published_version"]["prepared_data"]
    protocol = validate_prepared_data(reference, verify_audio=True)
    root = Path(reference["root"])
    inventory = {row["utterance"]: row for row in protocol["audio"]}
    for role in ("train", "dev", "hpo_validation", "final_test"):
        for row in read_manifest(root, role):
            assert inventory[row["ID"] + ".wav"]["split"] == role
    for line in (root / "validation_pairs.txt").read_text().splitlines():
        label, left, right = line.split()
        if label == "1":
            assert inventory[left]["session"] != inventory[right]["session"]
    assert protocol["split_statistics"]["dev"]["duration_seconds"] == 1


def test_missing_sessions_require_explicit_recording_split(tmp_path):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = labelled_options(source, sessions=False, roles=False)
    with pytest.raises(ValueError, match="separate recording sessions"):
        inspect_preparation(source, options)
    options["dev_split_unit"] = "utterance"
    inspection = inspect_preparation(source, options)
    assert inspection["unknown_session_recordings"] == 32
    prepared = prepare_audio(source, tmp_path / "prepared", options)
    validate_prepared_data(prepared, verify_audio=True)


def test_single_recording_speaker_remains_training_only(tmp_path):
    source = raw_audio(tmp_path / "raw")
    single = source / "single/session/a.wav"
    single.parent.mkdir(parents=True)
    sf.write(single, np.random.default_rng(1).normal(0, 0.1, 4000), 8000)
    prepared = prepare_audio(source, tmp_path / "prepared")
    protocol = validate_prepared_data(prepared, verify_audio=True)
    inventory = {row["utterance"]: row for row in protocol["audio"]}
    root = Path(prepared["root"])
    assert any(inventory[row["ID"] + ".wav"]["source_label"] == "single"
               for row in read_manifest(root, "train"))
    for role in ("dev", "hpo_validation", "final_test"):
        assert all(inventory[row["ID"] + ".wav"]["source_label"] != "single"
                   for row in read_manifest(root, role))


def test_explicit_split_leakage_is_rejected_before_audio_decode(tmp_path, monkeypatch):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = labelled_options(source)
    labels = source / "labels.csv"
    labels.write_text(labels.read_text().replace("person0,session1,validation", "person0,session1,test"))
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: pytest.fail("decoded before split validation"))
    with pytest.raises(ValueError, match="split speaker overlap"):
        prepare_audio(source, tmp_path / "invalid", options)
    assert not (tmp_path / "invalid").exists()


def test_manifest_partition_changes_invalidate_preparation_cache(tmp_path):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = PreparationOptions.from_dict(labelled_options(source))
    first, _ = cached_preparation(source, tmp_path / "cache", options)
    labels = source / "labels.csv"
    labels.write_text(labels.read_text().replace(",validation", ",TEMP").replace(",test", ",validation").replace(",TEMP", ",test"))
    second, reused = cached_preparation(source, tmp_path / "cache", options)
    assert not reused and first["protocol_sha256"] != second["protocol_sha256"]
    validate_prepared_data(first, verify_audio=True)


@pytest.mark.parametrize("contents,match", [
    ("path,speaker_id\na.wav\n", "malformed"),
    ("path,speaker_id,split\na.wav,a,\n", "split column"),
    ("path,speaker_id,path\na.wav,a,a.wav\n", "duplicate column"),
])
def test_malformed_import_manifest_has_actionable_error(tmp_path, contents, match):
    labels = tmp_path / "labels.csv"
    labels.write_text(contents)
    with pytest.raises(ValueError, match=match):
        inspect_preparation(tmp_path, {"labels_csv": "labels.csv"})


def test_imported_protocol_rejects_modified_frame_bounds(tmp_path):
    root = tmp_path / "prepared"
    prepare_audio(raw_audio(tmp_path / "raw"), root)
    rows = read_manifest(root, "train")
    rows[0]["stop"] = "1"
    with (root / "train.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = root / "prepared_protocol.json"
    protocol = json.loads(path.read_text())
    protocol["files"]["train.csv"] = sha256((root / "train.csv").read_bytes()).hexdigest()
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="frame bounds"):
        prepared_data_reference(root, verify_audio=True)


def test_explicit_train_dev_session_overlap_is_rejected(tmp_path):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = labelled_options(source)
    labels = source / "labels.csv"
    text = labels.read_text().replace("person4,session1,dev", "person4,session0,dev")
    labels.write_text(text)
    with pytest.raises(ValueError, match="train/dev recording sessions overlap"):
        inspect_preparation(source, options)


def test_preparation_cli_inspects_without_decode_and_publishes(tmp_path, monkeypatch, capsys):
    from scripts.tools.prepare_speaker_dataset import main

    source = raw_audio(tmp_path / "raw")
    arguments = ["--data-folder", str(source)]
    with monkeypatch.context() as patch:
        patch.setattr(sf, "read", lambda *a, **k: pytest.fail("inspection decoded audio"))
        assert main([*arguments, "--inspect-only"]) == 0
    assert json.loads(capsys.readouterr().out)["inspection"]["recordings"] == 32
    root = tmp_path / "prepared"
    assert main([*arguments, "--output-dir", str(root)]) == 0
    prepared_data_reference(root, verify_audio=True)
    with pytest.raises(SystemExit) as error:
        main([*arguments, "--output-dir", str(root)])
    assert error.value.code == 1
