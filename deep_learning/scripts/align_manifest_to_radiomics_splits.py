from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


def normalize_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cohort(path: Path, cohort: str) -> pd.DataFrame:
    frame = pd.read_excel(path, usecols=["Case", "center", "target"])
    frame = frame.rename(columns={"Case": "ID"})
    frame["ID"] = frame["ID"].map(normalize_id)
    frame["cohort"] = cohort
    if frame["ID"].duplicated().any():
        duplicated = frame.loc[frame["ID"].duplicated(keep=False), "ID"].tolist()
        raise ValueError(f"Duplicated IDs in {path}: {duplicated[:10]}")
    return frame[["ID", "cohort", "target", "center"]]


def read_assignment(path: Path, fold_column: str) -> pd.DataFrame:
    frame = pd.read_excel(path)
    required = {"ID", "target", "center", fold_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame[["ID", "target", "center", fold_column]].copy()
    frame["ID"] = frame["ID"].map(normalize_id)
    if frame["ID"].duplicated().any():
        raise ValueError(f"Duplicated IDs in {path}")
    return frame


def copy_split_files(source_parameters: Path, output_root: Path) -> list[dict[str, str]]:
    target_root = output_root / "splits"
    target_inner = target_root / "inner_splits"
    target_inner.mkdir(parents=True, exist_ok=True)

    source_files = [source_parameters / "outer_fold_assignments.xlsx"]
    source_files.extend(sorted((source_parameters / "inner_splits").glob("*.xlsx")))
    copied: list[dict[str, str]] = []
    for source in source_files:
        destination = (
            target_root / source.name
            if source.name == "outer_fold_assignments.xlsx"
            else target_inner / source.name
        )
        shutil.copy2(source, destination)
        frame = pd.read_excel(destination)
        frame.to_csv(destination.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        source_hash = sha256(source)
        destination_hash = sha256(destination)
        if source_hash != destination_hash:
            raise RuntimeError(f"Copied split hash mismatch: {source} -> {destination}")
        copied.append(
            {
                "source": str(source),
                "destination": str(destination),
                "sha256": source_hash,
            }
        )
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--radiomics-run-root", type=Path, required=True)
    parser.add_argument("--dl-input-root", type=Path, required=True)
    parser.add_argument("--stamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    radiomics_root = args.radiomics_run_root.resolve()
    dl_root = args.dl_input_root.resolve()
    parameters = radiomics_root / "parameters"
    run_manifest_path = parameters / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8-sig"))
    train_path = Path(run_manifest["development_file"])
    test_path = Path(run_manifest["independent_test_file"])

    development = read_cohort(train_path, "development")
    external = read_cohort(test_path, "external_test")
    cohort = pd.concat([development, external], ignore_index=True)
    if cohort["ID"].duplicated().any():
        raise ValueError("Development and external-test IDs overlap.")

    outer = read_assignment(parameters / "outer_fold_assignments.xlsx", "outer_fold")
    if set(outer["ID"]) != set(development["ID"]):
        raise ValueError("Radiomics outer split IDs differ from the development cohort IDs.")
    outer_check = development.merge(
        outer, on="ID", suffixes=("_cohort", "_split"), validate="one_to_one"
    )
    for column in ("target", "center"):
        if not (
            outer_check[f"{column}_cohort"].astype(int)
            == outer_check[f"{column}_split"].astype(int)
        ).all():
            raise ValueError(f"{column} differs between cohort and outer split.")

    manifest_path = dl_root / "manifest.csv"
    current = pd.read_csv(
        manifest_path, dtype={"ID": str, "source_nii_id": str}, keep_default_na=False
    )
    current["ID"] = current["ID"].map(normalize_id)
    if current["ID"].duplicated().any():
        raise ValueError("The current DL manifest contains duplicated IDs.")
    if not set(cohort["ID"]).issubset(set(current["ID"])):
        missing = sorted(set(cohort["ID"]) - set(current["ID"]))
        raise ValueError(f"Radiomics cohort IDs missing from DL manifest: {missing[:20]}")

    joined = cohort.merge(
        current[["ID", "cohort", "target", "center"]],
        on="ID",
        suffixes=("_radiomics", "_dl"),
        validate="one_to_one",
    )
    target_mismatch = joined.loc[
        joined["target_radiomics"].astype(int) != joined["target_dl"].astype(int), "ID"
    ].tolist()
    if target_mismatch:
        raise ValueError(f"target mismatch for IDs: {target_mismatch[:20]}")
    same_cohort = joined["cohort_radiomics"].eq(joined["cohort_dl"])
    center_mismatch_same_cohort = joined.loc[
        same_cohort
        & (
            joined["center_radiomics"].astype(int)
            != joined["center_dl"].astype(int)
        ),
        "ID",
    ].tolist()
    if center_mismatch_same_cohort:
        raise ValueError(
            "center mismatch within an unchanged cohort for IDs: "
            f"{center_mismatch_same_cohort[:20]}"
        )
    reassigned = joined.loc[
        ~same_cohort,
        [
            "ID",
            "cohort_dl",
            "cohort_radiomics",
            "center_dl",
            "center_radiomics",
            "target_radiomics",
        ],
    ].rename(
        columns={
            "cohort_dl": "previous_cohort",
            "cohort_radiomics": "aligned_cohort",
            "center_dl": "previous_center",
            "center_radiomics": "aligned_center",
            "target_radiomics": "target",
        }
    )

    backup_root = dl_root / "qc" / f"alignment_backup_{args.stamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(manifest_path, backup_root / "manifest.csv")
    for name in ("preparation_summary.json", "input_validation_report.json"):
        source = dl_root / "qc" / name
        if source.exists():
            shutil.copy2(source, backup_root / name)
    if (dl_root / "splits").exists():
        shutil.copytree(dl_root / "splits", backup_root / "splits")

    excluded = sorted(set(current["ID"]) - set(cohort["ID"]), key=lambda x: (len(x), x))
    pd.DataFrame({"ID": excluded}).to_csv(
        dl_root / "qc" / "excluded_previous_manifest_ids.csv",
        index=False,
        encoding="utf-8-sig",
    )
    reassigned.to_csv(
        dl_root / "qc" / "reassigned_previous_manifest_ids.csv",
        index=False,
        encoding="utf-8-sig",
    )

    aligned = cohort.merge(
        current.drop(columns=["cohort", "target", "center", "outer_fold"], errors="ignore"),
        on="ID",
        validate="one_to_one",
    )
    aligned = aligned.merge(
        outer[["ID", "outer_fold"]], on="ID", how="left", validate="one_to_one"
    )
    if aligned.loc[aligned["cohort"].eq("development"), "outer_fold"].isna().any():
        raise ValueError("At least one development case lacks an outer fold.")
    if aligned.loc[aligned["cohort"].eq("external_test"), "outer_fold"].notna().any():
        raise ValueError("External-test cases must not have an outer fold.")

    original_columns = current.columns.tolist()
    aligned = aligned[original_columns]
    aligned["target"] = aligned["target"].astype(int)
    aligned["center"] = aligned["center"].astype(int)
    aligned["outer_fold"] = aligned["outer_fold"].astype("Int64")
    cohort_order = pd.Categorical(
        aligned["cohort"], categories=["development", "external_test"], ordered=True
    )
    aligned = (
        aligned.assign(_cohort_order=cohort_order, _id_num=pd.to_numeric(aligned["ID"], errors="coerce"))
        .sort_values(["_cohort_order", "_id_num", "ID"], kind="stable")
        .drop(columns=["_cohort_order", "_id_num"])
        .reset_index(drop=True)
    )
    aligned.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    copied = copy_split_files(parameters, dl_root)

    summary_path = dl_root / "qc" / "preparation_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    else:
        summary = {}
    summary.update(
        {
            "total_cases": int(len(aligned)),
            "development_cases": int(aligned["cohort"].eq("development").sum()),
            "external_test_cases": int(aligned["cohort"].eq("external_test").sum()),
            "target_counts_development": {
                str(k): int(v)
                for k, v in aligned.loc[
                    aligned["cohort"].eq("development"), "target"
                ].value_counts().sort_index().items()
            },
            "target_counts_external_test": {
                str(k): int(v)
                for k, v in aligned.loc[
                    aligned["cohort"].eq("external_test"), "target"
                ].value_counts().sort_index().items()
            },
            "split_source_radiomics_run": str(radiomics_root),
            "split_alignment_timestamp": args.stamp,
            "images_and_masks_regenerated": False,
        }
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "status": "PASS",
        "created_at": datetime.now().isoformat(),
        "radiomics_run_root": str(radiomics_root),
        "radiomics_run_manifest_sha256": sha256(run_manifest_path),
        "radiomics_development_sha256": sha256(train_path),
        "radiomics_external_test_sha256": sha256(test_path),
        "dl_input_root": str(dl_root),
        "manifest_backup": str(backup_root / "manifest.csv"),
        "manifest_sha256_before": sha256(backup_root / "manifest.csv"),
        "manifest_sha256_after": sha256(manifest_path),
        "development_n": int(development.shape[0]),
        "external_test_n": int(external.shape[0]),
        "excluded_previous_manifest_ids": excluded,
        "reassigned_previous_manifest_ids": reassigned.to_dict(orient="records"),
        "target_mismatch_n": 0,
        "center_mismatch_within_unchanged_cohort_n": 0,
        "development_external_overlap_n": 0,
        "copied_split_files": copied,
        "images_and_masks_modified": False,
    }
    report_path = dl_root / "qc" / "radiomics_split_alignment.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
