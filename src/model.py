"""Models: Seq2Seq LSTM, seasonal-naive baseline, Ridge baseline."""
import numpy as np
import torch.nn as nn
from sklearn.linear_model import Ridge

import config as C


class Seq2Seq(nn.Module):
    """One-layer LSTM encoder over the past 168 h; its final (h, c) starts a
    one-layer LSTM decoder that reads the known future inputs of each target
    hour and emits one value per hour. No teacher forcing: the decoder never
    sees past or predicted flow."""

    def __init__(self, enc_dim, dec_dim, hidden=C.HIDDEN):
        super().__init__()
        self.enc = nn.LSTM(enc_dim, hidden, batch_first=True)
        self.dec = nn.LSTM(max(dec_dim, 1), hidden, batch_first=True)   # no features -> one zero input, see windows()
        self.out = nn.Linear(hidden, 1)

    def forward(self, enc, dec):                # [B, 168, E], [B, 24, D] -> [B, 24]
        _, state = self.enc(enc)
        h, _ = self.dec(dec, state)
        return self.out(h).squeeze(-1)


def seasonal_naive(flow, pos):
    """B1: the forecast for each target hour is the count one week earlier."""
    return flow[pos[:, None] + np.arange(C.HORIZON) - C.HIST]


def fit_ridge(x_train, y_train, x_val, val_score):
    """B2: multi-output Ridge; alpha picked by `val_score(prediction)` (lower is better)."""
    best = None
    for alpha in C.RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(x_train, y_train)
        score = val_score(model.predict(x_val))
        if best is None or score < best[0]:
            best = (score, alpha, model)
    return best[2], best[1]
