"""Protect held-out identities when a source contains the complete corpus."""

from hashlib import sha256
from pathlib import Path

from recipes.voxceleb.speaker_inventory import excluded_speaker_ids

from .contracts import DatasetSpec


def bind_evaluation_scope(
    dataset: DatasetSpec, exclusion_pairs: str | None
) -> None:
    if dataset.task_type != "speaker_verification" or not exclusion_pairs:
        return
    protocol = Path(exclusion_pairs).expanduser().resolve()
    speakers = excluded_speaker_ids(protocol)
    source = Path(dataset.source_uri)
    speech = source / "wav" if (source / "wav").is_dir() else source
    dataset.metadata.update(
        {
            "protected_speakers": sorted(speakers),
            "exclusion_protocol_sha256": sha256(
                protocol.read_bytes()
            ).hexdigest(),
            "contains_protected_speakers": any(
                (speech / speaker).exists() for speaker in speakers
            ),
        }
    )


def validate_mutation_scope(dataset: DatasetSpec) -> None:
    if dataset.metadata.get("contains_protected_speakers"):
        raise ValueError(
            "dataset contains protected evaluation speakers; filtering or rewriting "
            "requires a training-only view. Keep validation/test audio immutable."
        )
