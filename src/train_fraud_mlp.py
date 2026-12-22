import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


def sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def preprocess_data(df: pd.DataFrame):
    df = df.copy()
    if "transaction_id" in df.columns:
        df = df.drop(columns=["transaction_id"])

    y = df["is_fraud"].astype(float).to_numpy().reshape(-1, 1)
    X_df = df.drop(columns=["is_fraud"])

    if "amount_idr" in X_df.columns:
        X_df["amount_idr"] = np.log1p(np.clip(X_df["amount_idr"].astype(float), 0.0, None))

    cat_cols = [c for c in ["merchant_category", "channel"] if c in X_df.columns]
    X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False, dtype=float)
    num_cols = [
        c for c in [
            "amount_idr", "hour", "distance_from_home_km",
            "card_age_days", "txn_count_24h", "amount_to_avg_ratio"
        ] if c in X_df.columns
    ]

    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    num_idx = [feature_names.index(c) for c in num_cols]
    if num_idx:
        scaler = StandardScaler()
        X_train[:, num_idx] = scaler.fit_transform(X_train[:, num_idx])
        X_val[:, num_idx] = scaler.transform(X_val[:, num_idx])
        X_test[:, num_idx] = scaler.transform(X_test[:, num_idx])

    return X_train, y_train, X_val, y_val, X_test, y_test


class MLPNumPy:
    def __init__(self, layer_dims, hidden_act="tanh", seed=42):
        self.layer_dims = layer_dims
        self.hidden_act = hidden_act
        self.num_layers = len(layer_dims) - 1
        rng = np.random.default_rng(seed)

        self.W, self.b, self.vW, self.vb = [], [], [], []
        for i in range(self.num_layers):
            fan_in, fan_out = layer_dims[i], layer_dims[i + 1]
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.W.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out), dtype=float))
            self.vW.append(np.zeros((fan_in, fan_out), dtype=float))
            self.vb.append(np.zeros((1, fan_out), dtype=float))

    def _act_forward(self, z, is_output=False):
        if is_output:
            return sigmoid(z)
        if self.hidden_act == "tanh":
            return np.tanh(z)
        raise ValueError(f"Aktivasi tidak didukung: {self.hidden_act}")

    def forward(self, X):
        cache = {"A": [X], "Z": []}
        A = X
        for i in range(self.num_layers):
            Z = A @ self.W[i] + self.b[i]
            A = self._act_forward(Z, is_output=(i == self.num_layers - 1))
            cache["Z"].append(Z)
            cache["A"].append(A)
        return A, cache

    @staticmethod
    def bce_loss(y_true, y_pred, pos_weight=1.0):
        eps = 1e-12
        p = np.clip(y_pred, eps, 1.0 - eps)
        weights = np.where(y_true > 0.5, pos_weight, 1.0)
        return float(np.mean(-weights * (y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))))

    def backward(self, y_true, cache, pos_weight=1.0):
        batch_size = y_true.shape[0]
        grads_W = [None] * self.num_layers
        grads_b = [None] * self.num_layers

        weights = np.where(y_true > 0.5, pos_weight, 1.0)
        dZ = weights * (cache["A"][-1] - y_true) / batch_size

        for i in reversed(range(self.num_layers)):
            A_prev = cache["A"][i]
            grads_W[i] = A_prev.T @ dZ
            grads_b[i] = np.sum(dZ, axis=0, keepdims=True)
            if i > 0:
                dA_prev = dZ @ self.W[i].T
                Z_prev = cache["Z"][i - 1]
                dZ = dA_prev * (1.0 - np.tanh(Z_prev) ** 2)
        return grads_W, grads_b

    def step_momentum(self, grads_W, grads_b, lr=0.02, beta=0.9):
        for i in range(self.num_layers):
            self.vW[i] = beta * self.vW[i] + grads_W[i]
            self.vb[i] = beta * self.vb[i] + grads_b[i]
            self.W[i] -= lr * self.vW[i]
            self.b[i] -= lr * self.vb[i]

    def gradient_check(self, X_sample, y_sample, pos_weight=1.0, eps=1e-6):
        _, cache = self.forward(X_sample)
        gW, _ = self.backward(y_sample, cache, pos_weight=pos_weight)
        num_diffs, ana_diffs = [], []
        for i in range(self.num_layers):
            for idx in np.ndindex(self.W[i].shape):
                orig = self.W[i][idx]
                self.W[i][idx] = orig + eps
                lp = self.bce_loss(y_sample, self.forward(X_sample)[0], pos_weight)
                self.W[i][idx] = orig - eps
                lm = self.bce_loss(y_sample, self.forward(X_sample)[0], pos_weight)
                self.W[i][idx] = orig
                g_num = (lp - lm) / (2.0 * eps)
                g_ana = gW[i][idx]
                num_diffs.append(g_num - g_ana)
                ana_diffs.append(abs(g_num) + abs(g_ana))
        return float(np.linalg.norm(num_diffs) / (np.linalg.norm(ana_diffs) + 1e-12))


def best_threshold_f1(y_true, y_prob):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, float(t)
    return best_t, best_f1


def train_model(X_tr, y_tr, X_va, y_va, dims, lr, beta, pos_weight, epochs=100, batch_size=64, seed=42):
    model = MLPNumPy(dims, hidden_act="tanh", seed=seed)
    rng = np.random.default_rng(seed)
    n = X_tr.shape[0]
    tr_losses, va_losses = [], []

    for _ in range(epochs):
        perm = rng.permutation(n)
        X_s, y_s = X_tr[perm], y_tr[perm]
        for start in range(0, n, batch_size):
            xb, yb = X_s[start:start + batch_size], y_s[start:start + batch_size]
            _, cache = model.forward(xb)
            gW, gb = model.backward(yb, cache, pos_weight=pos_weight)
            model.step_momentum(gW, gb, lr=lr, beta=beta)
        tr_losses.append(model.bce_loss(y_tr, model.forward(X_tr)[0], pos_weight))
        va_losses.append(model.bce_loss(y_va, model.forward(X_va)[0], pos_weight))
    return model, tr_losses, va_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="transaksi_fraud.csv")
    parser.add_argument("--out", type=str, default="hasil")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    X_tr, y_tr, X_va, y_va, X_te, y_te = preprocess_data(df)

    pos_weight = max(float(np.sum(y_tr == 0)), 1.0) / max(float(np.sum(y_tr == 1)), 1.0)
    mini_mlp = MLPNumPy([X_tr.shape[1], 6, 3, 1], hidden_act="tanh", seed=42)
    grad_rel_err = mini_mlp.gradient_check(X_tr[:16], y_tr[:16], pos_weight=pos_weight)

    dims = [X_tr.shape[1], 16, 8, 4, 1]
    lr = 0.02

    model_mom, tr_mom, va_mom = train_model(X_tr, y_tr, X_va, y_va, dims, lr, 0.9, pos_weight)
    best_th, val_f1 = best_threshold_f1(y_va.ravel(), model_mom.forward(X_va)[0].ravel())

    te_prob_mom = model_mom.forward(X_te)[0].ravel()
    te_pred_mom = (te_prob_mom >= best_th).astype(int)
    y_te_flat = y_te.ravel().astype(int)

    model_no, tr_no, va_no = train_model(X_tr, y_tr, X_va, y_va, dims, lr, 0.0, pos_weight)
    te_prob_no = model_no.forward(X_te)[0].ravel()
    te_pred_no = (te_prob_no >= best_th).astype(int)

    metrics = {
        "nim": "251552010046",
        "nama": "Muhamad Arifin Hidayatullah",
        "config": {"hidden": [16, 8, 4], "act": "tanh", "lr": lr, "beta_main": 0.9, "batch_size": 64, "epochs": 100},
        "pos_weight": round(pos_weight, 4),
        "grad_check_rel_err": grad_rel_err,
        "val_threshold": round(best_th, 4),
        "val_f1_at_threshold": round(float(val_f1), 4),
        "test_momentum_0_9": {
            "confusion_matrix": confusion_matrix(y_te_flat, te_pred_mom).tolist(),
            "precision": round(float(precision_score(y_te_flat, te_pred_mom, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te_flat, te_pred_mom, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te_flat, te_pred_mom, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_te_flat, te_prob_mom)), 4),
        },
        "test_no_momentum_0_0": {
            "confusion_matrix": confusion_matrix(y_te_flat, te_pred_no).tolist(),
            "precision": round(float(precision_score(y_te_flat, te_pred_no, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te_flat, te_pred_no, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te_flat, te_pred_no, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_te_flat, te_prob_no)), 4),
        },
    }

    (out_dir / "metrik.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plt.figure(figsize=(8, 4.5))
    plt.plot(tr_mom, label="Train Loss (beta=0.9)")
    plt.plot(va_mom, label="Val Loss (beta=0.9)")
    plt.plot(tr_no, "--", label="Train Loss (beta=0)")
    plt.plot(va_no, "--", label="Val Loss (beta=0)")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BCE Loss")
    plt.title("Kurva Loss Latih & Validasi — P10B")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=180)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
