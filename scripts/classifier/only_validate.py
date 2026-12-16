import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from only_train import FeasibilityLSTM, normalise  # noqa: E402


def report(name, y, p, thr):
    pred = (p >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    tpr, tnr = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    print(f"\n{name}  (test set, threshold {thr})")
    print("            pred no  pred yes")
    print(f"  true no   {tn:7d}  {fp:8d}")
    print(f"  true yes  {fn:7d}  {tp:8d}")
    print(f"  Accuracy {(tp + tn) / len(y):.0%}   Balanced accuracy {(tpr + tnr) / 2:.0%}"
          f"   (always-yes: accuracy {y.mean():.0%}, balanced 50%)")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="feasibility_final.pt")
    ap.add_argument("--data", required=True, help="Prepared test .npz")
    ap.add_argument("--threshold", type=float, default=None, help="Default: the one saved with the model.")
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=False)
    d = np.load(args.data, allow_pickle=True)
    names = [str(n) for n in d["feature_names"]]
    if names != ck["feature_names"]:
        sys.exit("The test file has different features than the model was trained on.\n"
                 "Prepare it with the same prepare script and settings as the training data.")  # fmt: skip
    overlap = set(d["episode_index"].tolist()) & set(ck.get("trained_on_episodes", []))
    if overlap and "dataset" in d.files and any("classifier_demo_all" in str(x) for x in d["dataset"]):
        print(f"WARNING: these episodes were used for training: {sorted(overlap)}")

    thr = args.threshold if args.threshold is not None else ck.get("threshold", 0.5)
    X, L, y = d["X"], d["lengths"], d["y"].astype(np.float32)
    Xn = normalise(X, L, ck["mean"], ck["std"])
    runs = []
    for sd in ck["state_dicts"]:
        m = FeasibilityLSTM(X.shape[2], ck["hidden"], ck["dropout"])
        m.load_state_dict(sd)
        m.eval()
        with torch.no_grad():
            runs.append(torch.sigmoid(m(torch.from_numpy(Xn), torch.from_numpy(L))).numpy())
    runs = np.stack(runs)
    p = runs.mean(0)

    pb = None
    bl = ck.get("baseline")
    if bl is not None and "summary" in d.files:
        S = d["summary"].astype(np.float64)
        pb = 1 / (1 + np.exp(-(((S - bl["mean"]) / bl["std"]) @ bl["w"] + bl["b"])))

    print(f"Model {args.model}: trained on {len(ck.get('trained_on_episodes', []))} episodes, "
          f"{ck['settings']['epochs']} epochs, {len(ck['state_dicts'])} seeds")  # fmt: skip
    print(f"Test set {args.data}: {len(y)} episodes ({int(y.sum())} yes / {int(len(y) - y.sum())} no)\n")
    print(f"  {'episode':>7}  true   LSTM  (seed range){'   baseline' if pb is not None else ''}")
    for i in np.argsort(d["episode_index"]):
        wrong = "  <-- LSTM wrong" if (p[i] >= thr) != (y[i] == 1) else ""
        b = f"   {pb[i]:8.2f}" if pb is not None else ""
        print(f"  {d['episode_index'][i]:7d}  {int(y[i]):4d}   {p[i]:.2f}  ({runs[:, i].min():.2f}-{runs[:, i].max():.2f}){b}{wrong}")
    if pb is not None:
        report("BASELINE", y, pb, thr)
    report("LSTM", y, p, thr)


if __name__ == "__main__":
    main()