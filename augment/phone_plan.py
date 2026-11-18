"""Apply the frozen participant-level clean/phone-sim training allocation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

if __package__:
    from .augment import augment, load_profiles, stable_seed
else:  # Support direct script execution from this directory.
    from augment import augment, load_profiles, stable_seed


def load_phone_plan(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"participant_id", "split", "phone_condition", "country", "tb_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Phone plan missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    plan = {row["participant_id"]: row for row in rows}
    if len(plan) != len(rows):
        raise ValueError("Duplicate participant_id in phone plan")
    if any(r["phone_condition"] not in {"clean", "phone_sim"} or
           (r["split"] != "train" and r["phone_condition"] != "clean")
           for r in rows):
        raise ValueError("Invalid plan: only train participants may use phone_sim")
    return plan


def transform_train(audio: np.ndarray, sr: int, *, participant_id: str,
                    clip_id: str, epoch: int, phone_plan: dict[str, dict[str, str]],
                    global_seed: int = 20261109) -> tuple[np.ndarray, dict]:
    """Return canonical waveform unchanged for clean participants.

    Caller applies preprocess.prepare() before this function. Every cough
    from a participant shares one virtual-phone family during an epoch, but
    draws clip-specific noise/gain. Val/test never pass through this function.
    """
    row = phone_plan.get(participant_id)
    if row is None or row["split"] != "train":
        raise ValueError("transform_train requires a planned train participant")
    x = np.asarray(audio, dtype=np.float32)
    if row["phone_condition"] == "clean":
        return x.copy(), {"phone_condition": "clean", "profile": "none",
                          "participant_id": participant_id}
    train_names = sorted(load_profiles()["train"])
    phone = train_names[stable_seed(global_seed, "profile", participant_id, epoch) % len(train_names)]
    noise_seed = stable_seed(global_seed, "view", participant_id, clip_id, epoch)
    transformed, metadata = augment(x, sr, profile=phone, seed=noise_seed,
                                    return_metadata=True)
    metadata["phone_condition"] = "phone_sim"
    metadata["participant_id"] = participant_id
    return transformed, metadata
