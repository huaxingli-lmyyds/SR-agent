"""Select whole training recordings and verify SpeechBrain's static loader rows."""
import csv
from collections import defaultdict, deque
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile


def _half_recordings(recordings, policy, seed):
    rng = random.Random(seed)
    paths = sorted(recordings)
    rng.shuffle(paths)
    if policy in {"coverage_half", "short_half"}:
        sessions = defaultdict(lambda: defaultdict(list))
        for path in paths:
            speaker, session, _ = recordings[path]
            sessions[speaker][session].append(path)
        # Equal turns per speaker and session, but choose shorter recordings first.
        if policy == "short_half":
            for groups in sessions.values():
                for group in groups.values():
                    group.sort(key=lambda path: recordings[path][2], reverse=True)
        speakers = list(sessions)
        rng.shuffle(speakers)
        active = deque(deque(sessions[speaker].values()) for speaker in speakers)
        paths = []
        while active:
            speaker = active.popleft()
            session = speaker.popleft()
            paths.append(session.pop())
            if session:
                speaker.append(session)
            if speaker:
                active.append(speaker)

    target = math.fsum(item[2] for item in recordings.values()) / 2
    selected = set()
    seconds = 0.0
    for path in paths:
        duration = recordings[path][2]
        if seconds + duration >= target:
            if not selected or seconds + duration - target <= target - seconds:
                selected.add(path)
            break
        selected.add(path)
        seconds += duration
    return selected


def training_selection(dataset, annotation, root, policy, seed, fraction, output):
    """Return loader indices in original order. Only the main rank publishes the CSV."""
    if policy not in {"full", "random_half", "coverage_half", "short_half"}:
        raise ValueError(f"unknown training data policy: {policy}")
    if policy != "full" and fraction != 1:
        raise ValueError("recording selection requires a full rung data_fraction")
    if not 0 < fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1]")
    ids = dataset.data_ids
    recordings = {}
    with Path(annotation).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle, skipinitialspace=True)
        count = 0
        for index, row in enumerate(rows):
            key = row["ID"]
            path = row["wav"].replace("$data_root", str(root))
            item = dataset.data.get(key)
            duration = float(row["duration"])
            if (index >= len(ids) or key != ids[index] or item is None or
                item["wav"] != path or float(item["duration"]) != duration or
                any(str(item[k]) != row[k] for k in ("spk_id", "start", "stop"))):
                raise ValueError(f"training loader/manifest mismatch at row {index + 1}")
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"invalid training duration for {key}")
            recording = (row["spk_id"], Path(path).parent.name, duration)
            if recordings.setdefault(path, recording) != recording:
                raise ValueError(f"inconsistent recording metadata for {key}")
            count += 1
    if not count or count != len(ids):
        raise ValueError("training loader/manifest row count mismatch")

    selected = None if policy == "full" else _half_recordings(recordings, policy, seed)
    indices = (range(max(1, int(count * fraction))) if selected is None else
               [i for i, key in enumerate(ids) if dataset.data[key]["wav"] in selected])
    digest = sha256()
    used = set()
    speakers = set()
    sessions = set()
    temporary = None
    manifest = None
    fields = ("ID", "duration", "wav", "start", "stop", "spk_id")
    try:
        if output is not None:
            folder = Path(output)
            folder.mkdir(parents=True, exist_ok=True)
            temporary = NamedTemporaryFile("w", dir=folder, suffix=".csv.tmp", delete=False,
                                          encoding="utf-8", newline="")
            writer = csv.writer(temporary)
            writer.writerow(fields)
        for i in indices:
            key = ids[i]
            item = dataset.data[key]
            path = item["wav"]
            speaker, session, _ = recordings[path]
            speakers.add(speaker)
            sessions.add((speaker, session))
            used.add(path)
            values = [key, *(item[k] for k in fields[1:])]
            digest.update(json.dumps(values, ensure_ascii=False).encode() + b"\n")
            if temporary:
                writer.writerow(values)
        if temporary:
            temporary.close()
            manifest = folder / f"loader_{digest.hexdigest()}.csv"
            os.replace(temporary.name, manifest)
    finally:
        if temporary:
            temporary.close()
            Path(temporary.name).unlink(missing_ok=True)
    return indices, {"policy": policy, "seed": seed, "rows": len(indices),
                     "eligible_recordings": len(recordings),
                     "eligible_audio_seconds": math.fsum(value[2] for value in recordings.values()),
                     "eligible_speakers": len({value[0] for value in recordings.values()}),
                     "eligible_sessions": len({value[:2] for value in recordings.values()}),
                     "recordings": len(used), "speakers": len(speakers), "sessions": len(sessions),
                     "mean_recording_seconds": math.fsum(recordings[p][2] for p in used) / len(used),
                     "audio_seconds": math.fsum(recordings[p][2] for p in used),
                     "loader_sha256": digest.hexdigest(), "manifest": str(manifest) if manifest else None}
