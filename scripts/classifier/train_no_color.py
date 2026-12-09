#train with no color or left hand features for comparison

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def load(path):
    d = np.load(path, allow_pickle=True)
    return d["X"], d["lengths"], d["y"].astype(np.float32), list(d["feature_names"]), d["episode_index"]


def fit_normaliser(X, lengths, feature_names):
    """Mean / std per feature from the real (non-padded) frames of the given episodes.
    The 0/1 *_valid flags are left as they are."""
    frames = np.concatenate([X[i, :L] for i, L in enumerate(lengths)])
    mean, std = frames.mean(0), frames.std(0) + 1e-6
    is_flag = np.array([n.endswith("_valid") for n in feature_names])
    mean[is_flag], std[is_flag] = 0.0, 1.0
    return mean, std


def apply_normaliser(X, lengths, mean, std):
    Xn = (X - mean) / std
    for i, L in enumerate(lengths):
        Xn[i, L:] = 0.0
    return Xn.astype(np.float32)


class FeasibilityLSTM(nn.Module):
    """Encoder (LSTM) -> summary vector -> classifier (one neuron) -> logit."""

    def __init__(self, n_features, hidden=32, dropout=0.3):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_last, _) = self.encoder(packed)
        summary = self.dropout(h_last[-1])
        return self.classifier(summary).squeeze(-1)


def train_model(X, lengths, y, args, seed=0):
    torch.manual_seed(seed)
    model = FeasibilityLSTM(X.shape[2], args.hidden, args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1)))
    Xt, Lt, yt = torch.from_numpy(X), torch.from_numpy(lengths), torch.from_numpy(y)
    model.train()
    for epoch in range(args.epochs):
        opt.zero_grad()
        loss = loss_fn(model(Xt, Lt), yt)
        loss.backward()
        opt.step()
        if args.verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1:4d}  loss {loss.item():.4f}")
    return model


@torch.no_grad()
def predict(model, X, lengths):
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(X), torch.from_numpy(lengths))).numpy()


def leave_one_out(X, lengths, y, names, episodes, args):
    probs = np.zeros(len(y))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        mean, std = fit_normaliser(X[train], lengths[train], names)
        Xtr = apply_normaliser(X[train], lengths[train], mean, std)
        Xte = apply_normaliser(X[i : i + 1], lengths[i : i + 1], mean, std)
        seed_probs = [
            predict(train_model(Xtr, lengths[train], y[train], args, seed=s), Xte, lengths[i : i + 1])[0]
            for s in range(args.seeds)
        ]
        probs[i] = float(np.mean(seed_probs))
        spread = f"  (seeds {min(seed_probs):.2f}-{max(seed_probs):.2f})" if args.seeds > 1 else ""
        print(f"  held out episode {episodes[i]:3d}  true={int(y[i])}  P(feasible)={probs[i]:.2f}{spread}")
    return probs


def report(y, probs):
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("            pred no  pred yes")
    print(f"  true no   {tn:7d}  {fp:8d}")
    print(f"  true yes  {fn:7d}  {tp:8d}")
    print(f"Accuracy {(tp + tn) / len(y):.0%}   Balanced accuracy {(tpr + tnr) / 2:.0%}"
          f"   (always-yes baseline: accuracy {y.mean():.0%}, balanced 50%)")


def logreg_fit(S, y, l2=1.0, steps=2000, lr=0.1):
    """Plain logistic regression with L2, class-balanced, on standardised per-episode numbers."""
    w, b = np.zeros(S.shape[1]), 0.0
    cw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max(len(y) - y.sum(), 1)))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(S @ w + b)))
        g = cw * (p - y)
        w -= lr * (S.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def baseline(summary, names, y, episodes, l2):
    print("Baseline: logistic regression on per-episode summary numbers, leave-one-out")
    probs = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu, sd = summary[tr].mean(0), summary[tr].std(0) + 1e-6
        w, b = logreg_fit((summary[tr] - mu) / sd, y[tr], l2)
        probs[i] = 1 / (1 + np.exp(-(((summary[i] - mu) / sd) @ w + b)))
        print(f"  held out episode {episodes[i]:3d}  true={int(y[i])}  P(feasible)={probs[i]:.2f}")
    report(y, probs)
    mu, sd = summary.mean(0), summary.std(0) + 1e-6
    w, _ = logreg_fit((summary - mu) / sd, y, l2)
    print("\nWhat the baseline relies on (fit on all episodes; + pushes towards yes, - towards no):")
    for j in np.argsort(-np.abs(w)):
        print(f"  {names[j]:28s} {w[j]:+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="lstm_data.npz")
    ap.add_argument("--out", default="feasibility_lstm.pt")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--baseline", action="store_true", help="Also run logistic regression on the per-episode summary numbers (role features).")
    ap.add_argument("--l2", type=float, default=1.0, help="Regularisation strength for the baseline.")
    ap.add_argument("--seeds", type=int, default=1, help="Models per held-out episode (different random starts), averaged.")
    ap.add_argument("--verbose", action="store_true", help="Print the loss every 50 epochs.")
    args = ap.parse_args()
    X, lengths, y, names, episodes = load(args.data)
    print(f"Loaded {X.shape[0]} episodes, up to {X.shape[1]} frames, {X.shape[2]} features; "
          f"{int(y.sum())} yes / {int(len(y) - y.sum())} no\n")
    if args.baseline:
        d = np.load(args.data, allow_pickle=True)
        if "summary" not in d.files:
            print("No per-episode summary in this file; rebuild it with prepare_data.py (role features).\n")
        else:
            baseline(d["summary"].astype(np.float64), list(d["summary_names"]), y, episodes, args.l2)
            print("\n" + "=" * 60 + "\nLSTM\n")
    print("Leave-one-out:")
    probs = leave_one_out(X, lengths, y, names, episodes, args)
    report(y, probs)
    print("\nTraining final model(s) on all episodes ...")
    mean, std = fit_normaliser(X, lengths, names)
    Xn = apply_normaliser(X, lengths, mean, std)
    models = [train_model(Xn, lengths, y, args, seed=s) for s in range(args.seeds)]
    torch.save(
        {"state_dicts": [m.state_dict() for m in models], "mean": mean, "std": std, "feature_names": names,
         "hidden": args.hidden, "dropout": args.dropout},
        args.out,
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()