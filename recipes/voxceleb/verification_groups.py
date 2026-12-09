"""Summarize verification errors at the backend's pooled EER threshold."""
import csv
import math

from .verification_compat import parse_verification_pair


def duration_errors(lines, positives, negatives, threshold, short_seconds, enrol_csv, test_csv):
    if not math.isfinite(short_seconds) or short_seconds <= 0 or not math.isfinite(threshold):
        raise ValueError("invalid duration or score threshold")
    roles = []
    for path in (enrol_csv, test_csv):
        with open(path, encoding="utf-8-sig", newline="") as handle:
            roles.append({r["ID"]: (float(r["duration"]), r["spk_id"]) for r in csv.DictReader(handle)})
    scores = {1: iter(positives), 0: iter(negatives)}
    groups = {kind: {"positive": 0, "negative": 0, "false_accept": 0, "false_reject": 0,
                     "speakers": set()} for kind in ("short", "regular")}
    for n, line in enumerate(lines, 1):
        pair = parse_verification_pair(line, source="validation", line_number=n)
        if pair is None:
            continue
        label, enrol, test = pair
        durations, speakers = zip(roles[0][enrol], roles[1][test])
        if any(not math.isfinite(t) or t <= 0 for t in durations):
            raise ValueError("nonpositive or nonfinite verification duration")
        group = groups["short" if min(durations) < short_seconds else "regular"]
        group["speakers"].update(speakers)
        score = next(scores[label], None)
        if score is None or not math.isfinite(score):
            raise ValueError("missing or invalid verification score")
        group["positive" if label else "negative"] += 1
        if label and score <= threshold:
            group["false_reject"] += 1
        elif not label and score > threshold:
            group["false_accept"] += 1
    if any(next(it, None) is not None for it in scores.values()):
        raise ValueError("verification score count exceeds protocol")
    for group in groups.values():
        group["speakers"] = len(group["speakers"])
        for rate, error, total in (("frr", "false_reject", "positive"), ("far", "false_accept", "negative")):
            group[rate] = group[error] / group[total] if group[total] else None
    return {"threshold": threshold, "short_seconds": short_seconds, "groups": groups}
