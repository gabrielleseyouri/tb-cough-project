"""Manifest-driven local/server preprocessing, subset, QC, and stress test.

No download logic and no model training are hidden in this module. In
particular, it never makes a new split: the data owner's frozen split is read
from manifest.csv, and only rows explicitly marked test enter stress output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

if __package__:
    from .augment import augment, load_profiles, stable_seed
    from .preprocess import load_audio, prepare, quality_flags
else:  # Support direct script execution from this directory.
    from augment import augment, load_profiles, stable_seed
    from preprocess import load_audio, prepare, quality_flags


REQUIRED = {"clip_path", "country", "tb_label", "split"}
VALID_SPLITS = {"train", "val", "test", "test_in", "test_country"}


def read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = REQUIRED.difference(columns)
        if "participant_id" not in columns and "participant" not in columns:
            missing.add("participant_id (or Gabrielle's participant)")
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    seen_paths = set()
    participants: dict[str, tuple[str, str, str, str]] = {}
    for i, row in enumerate(rows, 2):
        if "participant_id" in columns and "participant" in columns and row["participant_id"] != row["participant"]:
            raise ValueError(f"Row {i}: participant and participant_id disagree")
        row["participant_id"] = row.get("participant_id") or row.get("participant", "")
        if any(not row.get(key, "").strip() for key in REQUIRED - {"split"}):
            raise ValueError(f"Blank required field on manifest row {i}")
        if not row["participant_id"].strip():
            raise ValueError(f"Blank participant on manifest row {i}")
        if row["tb_label"].strip() not in {"0", "1"}:
            raise ValueError(f"Row {i}: tb_label must be 0 or 1; review indeterminate labels")
        split = row["split"].strip().lower()
        if split and split not in VALID_SPLITS:
            raise ValueError(f"Row {i}: invalid split {split!r}; expected {sorted(VALID_SPLITS)}")
        row["split"] = split
        p = row["clip_path"].strip()
        if p in seen_paths:
            raise ValueError(f"Duplicate clip_path on row {i}: {p}")
        seen_paths.add(p)
        identity = (row["country"], row.get("site", ""), row["tb_label"], split)
        pid = row["participant_id"]
        if pid in participants and participants[pid] != identity:
            raise ValueError(
                f"Participant {pid} varies by country/site/label/split; "
                "fix participant leakage before processing"
            )
        participants[pid] = identity
    return columns, rows


def audio_path(row: dict, root: Path) -> Path:
    path = Path(row["clip_path"])
    return path if path.is_absolute() else root / path


def choose_solicited(rows: list[dict]) -> list[dict]:
    if "recording_type" not in rows[0]:
        return rows
    selected = [r for r in rows if r["recording_type"].strip().lower() == "solicited"]
    if not selected:
        raise ValueError("No solicited rows; check recording_type values and scope")
    return selected


def _write_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit(args: argparse.Namespace) -> None:
    _, rows = read_manifest(Path(args.manifest))
    eligible = choose_solicited(rows)
    counts: dict[str, dict] = {}
    for (split, country, label), group in sorted(
        _group(eligible, ("split", "country", "tb_label")).items()
    ):
        counts[f"{split or 'unassigned'}|{country}|TB={label}"] = {
            "clips": len(group),
            "participants": len({r["participant_id"] for r in group}),
        }
    if args.heldout_country:
        expected = "test_country" if any(r["split"] == "test_country" for r in eligible) else "test"
        offenders = [r for r in eligible if r["country"] == args.heldout_country
                     and r["split"] != expected]
        if offenders:
            raise ValueError(f"Held-out country {args.heldout_country} has "
                             f"{len(offenders)} clips outside {expected} split")
    summary = {"all_rows": len(rows), "solicited_rows": len(eligible),
               "by_split_country_label": counts,
               "split_is_frozen": all(r["split"] for r in rows)}
    encoded = json.dumps(summary, indent=2, ensure_ascii=False)
    print(encoded)
    if args.out:
        Path(args.out).write_text(encoded + "\n", encoding="utf-8")


def _group(rows: list[dict], fields: tuple[str, ...]) -> dict[tuple[str, ...], list[dict]]:
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in fields)].append(row)
    return groups


def sample(args: argparse.Namespace) -> None:
    columns, rows = read_manifest(Path(args.manifest))
    rows = eligible_rows(rows, args)
    selected = []
    # Stratification protects representation in a *smoke subset*; it is not
    # a replacement for participant-level train/val/test split design.
    for key, group in sorted(_group(choose_solicited(rows),
                                    ("split", "country", "tb_label")).items()):
        people = _group(group, ("participant_id",))
        ids = sorted(people, key=lambda pid: stable_seed(args.seed, "participant", *key, *pid))
        for pid in ids[:args.participants_per_stratum]:
            clips = sorted(people[pid],
                           key=lambda r: stable_seed(args.seed, "clip", r["clip_path"]))
            selected.extend(clips[:args.clips_per_participant])
    selected.sort(key=lambda r: (r["split"], r["participant_id"], r["clip_path"]))
    _write_rows(Path(args.out), columns, selected)
    print(f"Wrote {len(selected)} clips from "
          f"{len({r['participant_id'] for r in selected})} participants to {args.out}")


def eligible_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    """Optional explicit selection; never silently discard QC-flagged clips."""
    if getattr(args, "usable_only", False):
        if not rows:
            raise ValueError("No clips in the selected split")
        if "usable" not in rows[0]:
            raise ValueError("--usable-only requires Gabrielle's usable column")
        rows = [r for r in rows if r["usable"].strip().lower() in {"true", "1"}]
    if getattr(args, "splits", None):
        rows = [r for r in rows if r["split"] in args.splits]
    if not rows:
        raise ValueError("No rows left after requested filters")
    return rows


def plan(args: argparse.Namespace) -> None:
    """Freeze a clean vs phone-sim assignment at the participant level.

    Balance the clean proportion in each country/TB stratum, adding site when
    the manifest actually identifies sites.
    Labels are used only to balance allocation, never to choose distortion
    parameters or determine a phone profile.
    """
    _, rows = read_manifest(Path(args.manifest))
    rows = choose_solicited(rows)
    if any(not r["split"] for r in rows):
        raise ValueError("Freeze participant splits before assigning phone conditions")
    people = {r["participant_id"]: r for r in rows}
    train_people = [r for r in people.values() if r["split"] == "train"]
    if not train_people:
        raise ValueError("No solicited training participants in manifest")
    clean_ids: set[str] = set()
    # Gabrielle's manifest has no site column; do not fabricate a clinic.
    fields = ("country", "site", "tb_label") if "site" in rows[0] else ("country", "tb_label")
    strata = _group(train_people, fields)
    for key, group in sorted(strata.items()):
        ordered = sorted(group, key=lambda r: stable_seed(args.seed, "clean", r["participant_id"]))
        n = len(ordered)
        n_clean = math.floor(n * args.clean_fraction + 0.5)
        if n >= 2 and 0 < args.clean_fraction < 1:
            n_clean = max(1, min(n - 1, n_clean))
        clean_ids.update(r["participant_id"] for r in ordered[:n_clean])
    assignments = []
    for pid, row in sorted(people.items()):
        condition = "clean" if row["split"] != "train" or pid in clean_ids else "phone_sim"
        assignments.append({
            "participant_id": pid, "split": row["split"], "country": row["country"],
            "tb_label": row["tb_label"], "phone_condition": condition,
            "allocation_seed": args.seed,
        })
    columns = ["participant_id", "split", "country", "tb_label", "phone_condition",
               "allocation_seed"]
    _write_rows(Path(args.out), columns, assignments)
    actual_clean = len(clean_ids)
    print(f"Wrote {args.out}: {actual_clean}/{len(train_people)} train participants "
          f"({actual_clean / len(train_people):.1%}) stay clean; "
          f"{len(train_people) - actual_clean} get phone simulation. "
          "All val/test participants remain clean in the normal evaluation.")


def qc(args: argparse.Namespace) -> None:
    _, rows = read_manifest(Path(args.manifest))
    rows = choose_solicited(rows)
    if args.max_clips is not None:
        rows = rows[:args.max_clips]
    result = []
    root = Path(args.data_root)
    for row in rows:
        p = audio_path(row, root)
        info = {"clip_path": row["clip_path"],
                "participant_id": row["participant_id"]}
        if not p.is_file():
            info.update(status="missing", warnings="file_not_available")
        else:
            try:
                audio, sr = load_audio(p)
                quality = quality_flags(audio, sr)
                info.update(status="flagged" if quality["warnings"] else "ok", **quality)
            except (OSError, ValueError, RuntimeError) as exc:
                info.update(status="error", warnings=str(exc)[:250])
        result.append(info)
    fields = ["clip_path", "participant_id", "status", "sample_rate", "duration_s",
              "peak_dbfs", "rms_dbfs", "clipped_fraction", "warnings"]
    _write_rows(Path(args.out), fields, result)
    print(f"QC {len(result)} clips: {dict(Counter(r['status'] for r in result))}; "
          "review flagged clips and label balance before excluding any")


def stress(args: argparse.Namespace) -> None:
    columns, rows = read_manifest(Path(args.manifest))
    if any(not r["split"] for r in rows):
        raise ValueError("Freeze train/val/test splits before building stress set")
    if args.test_split is None:
        test_names = {r["split"] for r in rows if r["split"].startswith("test")}
        if len(test_names) != 1:
            raise ValueError("Choose --test-split test_in or test_country explicitly")
        test_split = test_names.pop()
    else:
        test_split = args.test_split
    rows = eligible_rows([r for r in choose_solicited(rows) if r["split"] == test_split], args)
    if not rows:
        raise ValueError(f"Manifest has no eligible solicited {test_split} clips")
    if args.max_clips is not None:
        rows = sorted(rows, key=lambda r: stable_seed(args.seed, r["clip_path"]))[:args.max_clips]
    profiles = load_profiles(args.profiles)
    names = args.phone or sorted(profiles["heldout"])
    unknown = set(names).difference(profiles["heldout"])
    if unknown:
        raise ValueError(f"Stress set must use heldout profiles only: {sorted(unknown)}")
    print(f"Paired stress plan: {len(rows)} test clips x {len(names)} "
          f"heldout profiles = {len(rows) * len(names)} new WAV files")
    if args.dry_run:
        return
    destination = Path(args.out_dir)
    (destination / "audio").mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        wave, sr = load_audio(audio_path(row, Path(args.data_root)))
        qc_info = quality_flags(wave, sr)
        canonical = prepare(wave, sr, target_seconds=args.seconds)
        for name in names:
            seed = stable_seed(args.seed, "stress", row["clip_path"], name)
            altered, info = augment(canonical, 16_000, profile=name, seed=seed,
                                    return_metadata=True, allow_heldout=True,
                                    profile_path=args.profiles)
            filename = f"{stable_seed('file', row['clip_path'], name):016x}_{name}.wav"
            relative = Path("audio") / filename
            wavfile.write(destination / relative, 16_000, altered)
            record = dict(row)
            record.update(clip_path=relative.as_posix(),
                          source_clip_path=row["clip_path"],
                          phone_profile=name, phone_seed=str(seed),
                          source_qc=qc_info["warnings"],
                          distortion_json=json.dumps(info, separators=(",", ":")))
            records.append(record)
    output = destination / "stress_manifest.csv"
    _write_rows(output, columns + ["source_clip_path", "phone_profile", "phone_seed",
                                   "source_qc", "distortion_json"], records)
    print(f"Wrote paired test-only stress set to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    a = subs.add_parser("audit", help="Validate identity/split leakage and count strata")
    a.add_argument("--manifest", required=True)
    a.add_argument("--heldout-country", help="Optional frozen holdout country name")
    a.add_argument("--out", help="Optional JSON summary path")
    a.set_defaults(func=audit)

    s = subs.add_parser("sample", help="Deterministic tiny manifest; no audio download")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--participants-per-stratum", type=int, default=3)
    s.add_argument("--clips-per-participant", type=int, default=5)
    s.add_argument("--seed", type=int, default=20261109)
    s.add_argument("--split", dest="splits", action="append", choices=sorted(VALID_SPLITS),
                   help="Restrict pilot to this frozen split (repeatable)")
    s.add_argument("--usable-only", action="store_true", help="Use Gabrielle's QC eligibility")
    s.set_defaults(func=sample)

    p = subs.add_parser("plan", help="Freeze a label-balanced clean training fraction")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clean-fraction", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=20261109)
    p.set_defaults(func=plan)

    q = subs.add_parser("qc", help="Read only referenced local files; log unusable clips")
    q.add_argument("--manifest", required=True)
    q.add_argument("--data-root", default=".")
    q.add_argument("--out", required=True)
    q.add_argument("--max-clips", type=int)
    q.set_defaults(func=qc)

    t = subs.add_parser("stress", help="Generate fixed heldout-phone test audio")
    t.add_argument("--manifest", required=True)
    t.add_argument("--data-root", default=".")
    t.add_argument("--out-dir", required=True)
    t.add_argument("--profiles", default=str(Path(__file__).with_name("phone_profiles.json")))
    t.add_argument("--phone", action="append", help="Named heldout phone (repeatable)")
    t.add_argument("--seed", type=int, default=20261109)
    t.add_argument("--seconds", type=float, default=0.5)
    t.add_argument("--max-clips", type=int, help="For a small integration run")
    t.add_argument("--test-split", choices=["test", "test_in", "test_country"],
                   help="Choose one frozen test set; required when both test sets exist")
    t.add_argument("--usable-only", action="store_true", help="Use Gabrielle's QC eligibility")
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(func=stress)

    args = parser.parse_args()
    if args.command == "sample" and (args.participants_per_stratum < 1 or
                                      args.clips_per_participant < 1):
        parser.error("Sample counts must be positive")
    if args.command == "plan" and not 0 < args.clean_fraction < 1:
        parser.error("--clean-fraction must be strictly between 0 and 1")
    if args.command in {"qc", "stress"} and args.max_clips is not None and args.max_clips < 1:
        parser.error("--max-clips must be positive")
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
