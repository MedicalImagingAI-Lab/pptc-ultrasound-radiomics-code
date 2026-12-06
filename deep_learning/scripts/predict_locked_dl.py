"""Evaluate the frozen EfficientNetV2-S model on the refreshed test cohort."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dl_radiomics.dataset import DualRegionDataset
from dl_radiomics.metrics import multiclass_metrics
from dl_radiomics.training import predict
from checkpoint_utils import load_model, seed_everything, sha256

ROOT = Path(os.environ.get("PPTC_WORKSPACE", "data")).resolve() / "DL"
DATA = ROOT / "origin_lesion_peri1mm_224_292"
RUN = ROOT / "model_runs/origin_lesion_peri1mm_three_backbone_multigrid_aligned_190_68_20261008_0031"
LOCK = RUN / "locked_full_development_refit"
CLASSES = [0, 1, 2]
PROB = [f"prob_class_{c}" for c in CLASSES]


def read(path):
    return pd.read_csv(path, dtype={"ID": str})


def metrics(frame):
    probabilities = frame[PROB].to_numpy()
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
    return multiclass_metrics(frame.target.to_numpy(), probabilities, CLASSES)


def main():
    lock = json.loads((LOCK / "locked_selected_model.json").read_text())
    backbone = lock["selected_backbone"]
    assert backbone == "efficientnetv2_s"
    checkpoint = LOCK / "models" / backbone / "model.pt"
    config = json.loads((RUN / "config_snapshot.json").read_text())
    manifest = read(DATA / "manifest.csv")
    train = manifest.loc[manifest.cohort.eq("development")].set_index("ID")
    test = manifest.loc[manifest.cohort.eq("external_test")].reset_index(drop=True)
    assert len(manifest) == 292 and manifest.ID.is_unique and len(train) == 190 and len(test) == 102
    source_test = pd.read_excel(ROOT.parent / "clinical_US/test_new.xlsx", dtype={"ID": str})
    assert source_test[["ID", "target"]].equals(test[["ID", "target"]])
    for row in manifest.itertuples():
        for key, hash_key in [("image_path", "image_sha256"), ("lesion_mask_path", "lesion_sha256"),
                              ("peri1mm_mask_path", "peri1mm_sha256")]:
            assert sha256(DATA / getattr(row, key)) == getattr(row, hash_key), row.ID
    oof = read(RUN / "predictions" / f"{backbone}_oof_probabilities.csv")
    assert oof.ID.is_unique and set(oof.ID) == set(train.index)
    assert np.array_equal(oof.target, train.loc[oof.ID, "target"])
    fold_records = []
    for fold in range(1, 6):
        part = oof.loc[train.loc[oof.ID, "outer_fold"].to_numpy() == fold]
        saved = read(RUN / "outer_cv" / f"outer_fold_{fold}" / "outer_refit" /
                     backbone / "outer_validation_probabilities.csv")
        pd.testing.assert_frame_equal(part.sort_values("ID").reset_index(drop=True),
                                      saved[part.columns].sort_values("ID").reset_index(drop=True))
        fold_records.append({"outer_fold": fold, **metrics(part)})
    oof.insert(2, "outer_fold", train.loc[oof.ID, "outer_fold"].astype(int).to_numpy())

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, backbone, Path(os.environ.get("PPTC_DL_WEIGHTS", config["weights_root"])), device)
    loader = DataLoader(DualRegionDataset(test, DATA), batch_size=16, shuffle=False, num_workers=0)
    with torch.inference_mode():
        scored = predict(model, loader, device)
    assert scored["ID"] == test.ID.tolist() and np.array_equal(scored["target"], test.target)
    predictions = pd.DataFrame(scored["probabilities"], columns=PROB)
    predictions.insert(0, "target", scored["target"])
    predictions.insert(0, "ID", scored["ID"])
    prior = read(LOCK / "external_test_selected_model_probabilities.csv")
    common = predictions.merge(prior, on=["ID", "target"], suffixes=("_new", "_old"), validate="1:1")
    assert len(common) == 25
    delta = float(np.abs(common[[c + "_new" for c in PROB]].to_numpy() -
                         common[[c + "_old" for c in PROB]].to_numpy()).max())
    assert delta < 1e-4, delta
    report = {
        "development_oof": metrics(oof),
        "outer_validation": fold_records,
        "external_test": metrics(predictions),
    }
    out = DATA / ("locked_dl_evaluation_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(exist_ok=False)
    summary = []
    for name, frame in (("development_oof", oof), ("external_test", predictions)):
        frame["predicted_label"] = np.asarray(CLASSES)[frame[PROB].to_numpy().argmax(axis=1)]
        path = out / f"{name}_predictions.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        assert read(path).ID.equals(frame.ID)
        summary.append({"cohort": name, **report[name]})
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                  for r in summary]).to_csv(out / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                  for r in fold_records]).to_csv(out / "outer_validation_metrics.csv", index=False, encoding="utf-8-sig")
    (out / "metrics_and_audit.json").write_text(json.dumps({
        **report, "backbone": backbone, "device": str(device), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint), "overlap_with_previous_test_n": len(common),
        "overlap_max_absolute_probability_difference": delta,
    }, indent=2), encoding="utf-8")
    print(out)
    for row in summary:
        print({k: row[k] for k in ("cohort", "n", "macro_ovr_auc", "overall_accuracy",
                                    "balanced_accuracy", "macro_f1")})
    print("validation fold mean AUC", np.mean([r["macro_ovr_auc"] for r in fold_records]))


if __name__ == "__main__":
    main()
