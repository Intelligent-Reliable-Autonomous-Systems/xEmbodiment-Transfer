import argparse

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class FeasibilityLSTM(nn.Module):
    """Encoder (LSTM) -> summary vector -> classifier (one neuron); sigmoid(output) = P(feasible)."""

    def __init__(self, n_features, hidden=16, dropout=0.3):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.encoder(packed)
        return self.classifier(self.dropout(h[-1])).squeeze(-1)


def fit_normaliser(X, lengths, names):
    frames = np.concatenate([X[i, :L] for i, L in enumerate(lengths)])
    mean, std = frames.mean(0), frames.std(0) + 1e-6
    flag = np.array([n.endswith("_valid") for n in names])
    mean[flag], std[flag] = 0.0, 1.0
    return mean, std


def normalise(X, lengths, mean, std):
    Xn = (X - mean) / std
    for i, L in enumerate(lengths):
        Xn[i, L:] = 0.0
    return Xn.astype(np.float32)


def logreg_fit(S, y, l2=1.0, steps=2000, lr=0.1):
    w, b = np.zeros(S.shape[1]), 0.0
    cw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max(len(y) - y.sum(), 1)))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(S @ w + b)))
        g = cw * (p - y)
        w -= lr * (S.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="lstm_data_role.npz")
    ap.add_argument("--out", default="feasibility_final.pt")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="Episode numbers to leave out.")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    keep = ~np.isin(d["episode_index"], args.exclude)
    X, L, y = d["X"][keep], d["lengths"][keep], d["y"][keep].astype(np.float32)
    names = [str(n) for n in d["feature_names"]]
    eps = d["episode_index"][keep]
    print(f"Training on ALL {len(y)} episodes ({int(y.sum())} yes / {int(len(y) - y.sum())} no), "
          f"{X.shape[2]} features, {args.epochs} epochs, {args.seeds} seeds")  # fmt: skip

    mean, std = fit_normaliser(X, L, names)
    Xn = normalise(X, L, mean, std)
    Xt, Lt, yt = torch.from_numpy(Xn), torch.from_numpy(L), torch.from_numpy(y)
    n_pos = y.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - n_pos) / max(n_pos, 1)))

    state_dicts = []
    for s in range(args.seeds):
        torch.manual_seed(s)
        model = FeasibilityLSTM(X.shape[2], args.hidden, args.dropout)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for epoch in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            loss = loss_fn(model(Xt, Lt), yt)
            loss.backward()
            opt.step()
        print(f"  seed {s}: final training loss {loss.item():.3f}")
        state_dicts.append(model.state_dict())

    baseline = None
    if "summary" in d.files:
        S = d["summary"][keep].astype(np.float64)
        mu, sd = S.mean(0), S.std(0) + 1e-6
        w, b = logreg_fit((S - mu) / sd, y, args.l2)
        baseline = {"w": w, "b": b, "mean": mu, "std": sd, "names": [str(n) for n in d["summary_names"]]}

    torch.save({
        "state_dicts": state_dicts, "mean": mean, "std": std, "feature_names": names,
        "hidden": args.hidden, "dropout": args.dropout, "threshold": args.threshold,
        "settings": vars(args), "trained_on_episodes": eps.tolist(), "baseline": baseline,
    }, args.out)  # fmt: skip
    print(f"\nSaved {args.out}. Score it on new demos with evaluate.py.")


if __name__ == "__main__":
    main()