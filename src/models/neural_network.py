"""Feed-forward neural network (SPEC.md §3.1): Input -> Dense(64) -> ReLU
-> Dense(32) -> ReLU -> Output. Deliberately small and a secondary check on
whether flexibility beyond tree ensembles helps at this data scale, not a
project pillar.

Tuning (SPEC.md §5): architecture fixed, only `learning_rate` and `dropout`
are searched -- 3x3 = 9 combinations, so an exhaustive grid search is used
rather than random sampling (still inside the 25-iteration budget cap, and
simpler code for 9 candidates). Trained with early stopping, patience = 10
epochs, on the walk-forward folds (SPEC.md §4) -- never the final test set.

Quantile heads: one network output per quantile level, trained jointly
with summed pinball loss, covering exactly the calibration grid named in
SPEC.md §6 (50/60/70/80/90/95% nominal levels) so `predict_interval` can
serve every level the evaluation framework needs. Outputs are sorted
ascending at both train and inference time -- the standard fix for
quantile crossing between independently-parameterized heads. The median
(50th percentile) head doubles as the point prediction.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.data.splits import walk_forward_folds

SEED = 42
LR_GRID = [1e-2, 1e-3, 1e-4]
DROPOUT_GRID = [0, 0.1, 0.2]
PATIENCE = 10
SEARCH_MAX_EPOCHS = 150
FINAL_MAX_EPOCHS = 300

# SPEC.md §6 calibration grid, expressed as the quantile levels (alphas)
# needed to build each nominal interval's lower/upper edge, plus the median.
LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
ALPHAS = sorted({0.5} | {(1 - l) / 2 for l in LEVELS} | {(1 + l) / 2 for l in LEVELS})
MEDIAN_IDX = ALPHAS.index(0.5)
_ALPHAS_TENSOR = torch.tensor(ALPHAS, dtype=torch.float32)


class _QuantileMLP(nn.Module):
    def __init__(self, input_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, len(ALPHAS)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        out, _ = torch.sort(out, dim=1)  # prevent quantile crossing
        return out


def _pinball_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    errors = target.unsqueeze(1) - preds
    return torch.maximum(_ALPHAS_TENSOR * errors, (_ALPHAS_TENSOR - 1) * errors).mean()


def _train(X_tr, y_tr, X_val, y_val, lr: float, dropout: float, max_epochs: int, seed: int) -> tuple[_QuantileMLP, float]:
    torch.manual_seed(seed)
    model = _QuantileMLP(X_tr.shape[1], dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0

    for _ in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = _pinball_loss(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = _pinball_loss(model(X_val), y_val).item()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def _tail_split(n: int, val_frac: float = 0.15) -> int:
    return max(1, int(n * (1 - val_frac)))


class NeuralNetworkModel:
    def __init__(self, walk_forward_step: pd.DateOffset, seed: int = SEED):
        self.walk_forward_step = walk_forward_step
        self.seed = seed
        self.model: _QuantileMLP | None = None
        self.best_params_ = None
        self._x_scaler = StandardScaler()
        self._y_scaler = StandardScaler()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "NeuralNetworkModel":
        folds = walk_forward_folds(X_train.index, step=self.walk_forward_step)
        X_arr = X_train.to_numpy(dtype=np.float32)
        y_arr = y_train.to_numpy(dtype=np.float32).reshape(-1, 1)

        best_combo, best_score = None, float("inf")
        for lr in LR_GRID:
            for dropout in DROPOUT_GRID:
                fold_scores = []
                for train_idx, val_idx in folds:
                    xs, ys = StandardScaler(), StandardScaler()
                    X_tr = torch.tensor(xs.fit_transform(X_arr[train_idx]), dtype=torch.float32)
                    y_tr = torch.tensor(ys.fit_transform(y_arr[train_idx]).ravel(), dtype=torch.float32)
                    X_val = torch.tensor(xs.transform(X_arr[val_idx]), dtype=torch.float32)
                    y_val = torch.tensor(ys.transform(y_arr[val_idx]).ravel(), dtype=torch.float32)

                    _, val_loss = _train(X_tr, y_tr, X_val, y_val, lr, dropout, SEARCH_MAX_EPOCHS, self.seed)
                    fold_scores.append(val_loss)

                mean_score = float(np.mean(fold_scores)) if fold_scores else float("inf")
                if mean_score < best_score:
                    best_score, best_combo = mean_score, {"learning_rate": lr, "dropout": dropout}

        self.best_params_ = best_combo

        X_scaled = self._x_scaler.fit_transform(X_arr)
        y_scaled = self._y_scaler.fit_transform(y_arr).ravel()
        split = _tail_split(len(X_scaled))
        X_tr = torch.tensor(X_scaled[:split], dtype=torch.float32)
        y_tr = torch.tensor(y_scaled[:split], dtype=torch.float32)
        X_val = torch.tensor(X_scaled[split:], dtype=torch.float32)
        y_val = torch.tensor(y_scaled[split:], dtype=torch.float32)

        self.model, _ = _train(
            X_tr, y_tr, X_val, y_val,
            best_combo["learning_rate"], best_combo["dropout"], FINAL_MAX_EPOCHS, self.seed,
        )
        return self

    def _predict_quantiles(self, X_test: pd.DataFrame) -> np.ndarray:
        X_scaled = self._x_scaler.transform(X_test.to_numpy(dtype=np.float32))
        with torch.no_grad():
            preds_scaled = self.model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
        # same linear y-scaler applies to every quantile column of the same target
        return preds_scaled * self._y_scaler.scale_[0] + self._y_scaler.mean_[0]

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self._predict_quantiles(X_test)[:, MEDIAN_IDX]

    def predict_interval(self, X_test: pd.DataFrame, level: float):
        if level not in LEVELS:
            raise ValueError(f"NeuralNetworkModel only supports the SPEC.md §6 grid {LEVELS}, got {level}")
        lower_alpha, upper_alpha = (1 - level) / 2, (1 + level) / 2
        preds = self._predict_quantiles(X_test)
        return preds[:, ALPHAS.index(lower_alpha)], preds[:, ALPHAS.index(upper_alpha)]
