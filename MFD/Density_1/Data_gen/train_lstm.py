from pathlib import Path
from numpy import (load, save, float32, mean, std, column_stack,
                   sqrt, sum, zeros)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

import matplotlib.pyplot as plt

# ─── CONFIG ──────────────────────────────────────────────────────────────────

K                 = 10    # window size — geometries seen per training sample
N_UNITS           = 128
DROPOUT           = 0.1   # drops random inputs at each step during training
RECURRENT_DROPOUT = 0.1   # drops random recurrent connections during training
LEARNING_RATE     = 1e-3
EPOCHS            = 10000
PATIENCE          = 500
BATCH_SIZE        = 16

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")     # (n_pod, N_geom)
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")     # (n_pod, N_geom)
train_mask = load(DATA_DIR / "r_train_mask.npy")
r_values   = load(DATA_DIR / "r_values.npy")       # sorted ascending

# ── Build arrays ──────────────────────────────────────────────────────────────

r_col = r_values.reshape(-1, 1).astype(float32)
X_in  = column_stack([X_coef_LF.T, r_col]).astype(float32)  # (N_geom, n_pod+1)
Y_out = X_coef_HF.T.astype(float32)                          # (N_geom, n_pod)

X_train = X_in[train_mask]
Y_train = Y_out[train_mask]

n_train = X_train.shape[0]
n_in    = X_train.shape[1]
n_pod   = Y_train.shape[1]

print(f"n_pod    : {n_pod}")
print(f"Training : {n_train} geometries  (r ≤ {r_values[train_mask].max():.3f} Å)")
print(f"Extrap   : {(~train_mask).sum()} geometries  (r >  {r_values[train_mask].max():.3f} Å)")

# ── Normalise ─────────────────────────────────────────────────────────────────

X_mean = mean(X_train, axis=0)
X_std  = std(X_train,  axis=0) + 1e-8
Y_mean = mean(Y_train, axis=0)
Y_std  = std(Y_train,  axis=0) + 1e-8

X_train_n = (X_train - X_mean) / X_std
Y_train_n = (Y_train - Y_mean) / Y_std

# ── Sliding windows ───────────────────────────────────────────────────────────
# Each window: K consecutive geometries in r-order
# (n_windows, K, n_in)  →  (n_windows, K, n_pod)

n_windows = n_train - K + 1
X_windows = zeros((n_windows, K, n_in),  dtype=float32)
Y_windows = zeros((n_windows, K, n_pod), dtype=float32)

for i in range(n_windows):
    X_windows[i] = X_train_n[i : i + K]
    Y_windows[i] = Y_train_n[i : i + K]

print(f"\n{n_windows} training windows of length K={K}")
print(f"Effective training samples : {n_windows}  (was 1 before)")
print()

# ── Build model ───────────────────────────────────────────────────────────────
# input_shape=(None, n_in) — accepts any sequence length at inference

model = Sequential([
    LSTM(N_UNITS,
         dropout=DROPOUT,
         recurrent_dropout=RECURRENT_DROPOUT,
         return_sequences=True,
         input_shape=(None, n_in)),
    Dense(n_pod),
])
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="mse")
model.summary()
print()

# ── Train ─────────────────────────────────────────────────────────────────────

early_stop = EarlyStopping(monitor="loss", patience=PATIENCE,
                            restore_best_weights=True, verbose=1)

history = model.fit(
    X_windows, Y_windows,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=0,
)

print(f"\nFinal train MSE (normalised): {history.history['loss'][-1]:.6f}")

# ── Full-sequence inference ───────────────────────────────────────────────────
# Feed all 151 geometries as one sequence — LSTM warms up on training region
# then carries its hidden state into the extrapolation region.

X_full_n   = (X_in - X_mean) / X_std
X_seq_full = X_full_n.reshape(1, -1, n_in)          # (1, N_geom, n_in)

Y_pred_n   = model.predict(X_seq_full, verbose=0)[0]                  # (N_geom, n_pod)
Y_pred     = (Y_pred_n * Y_std + Y_mean).astype(float32)

train_err = float(sqrt(sum((Y_pred[train_mask]  - Y_train          )**2))
                / sqrt(sum(Y_train**2)))
extrap_err = float(sqrt(sum((Y_pred[~train_mask] - Y_out[~train_mask])**2))
                 / sqrt(sum(Y_out[~train_mask]**2)))

print(f"Train  rel-L2 : {train_err:.6f}")
print(f"Extrap rel-L2 : {extrap_err:.6f}")

# ── Training curve ────────────────────────────────────────────────────────────

plt.figure(figsize=(7, 4))
plt.semilogy(history.history["loss"], label="train (windowed MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE (normalised)")
plt.title(f"LSTM training curve  (K={K}, units={N_UNITS}, dropout={DROPOUT})")
plt.legend()
plt.tight_layout()
plt.show()

# ── Save ──────────────────────────────────────────────────────────────────────

model.save(DATA_DIR / "lstm_hf.keras")

save(DATA_DIR / "lstm_X_mean.npy", X_mean)
save(DATA_DIR / "lstm_X_std.npy",  X_std)
save(DATA_DIR / "lstm_Y_mean.npy", Y_mean)
save(DATA_DIR / "lstm_Y_std.npy",  Y_std)

print(f"\nSaved → {DATA_DIR}/lstm_hf.keras")
