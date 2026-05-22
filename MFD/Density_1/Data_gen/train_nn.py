from pathlib import Path
from numpy import load, save, float32, mean, std, column_stack
from numpy.random import default_rng

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

import matplotlib.pyplot as plt

# ─── CONFIG ──────────────────────────────────────────────────────────────────

N_HIDDEN      = 64       # hidden units in the single layer
L2_REG        = 3e-3     # L2 weight decay
LEARNING_RATE = 1e-3
EPOCHS        = 10000
PATIENCE      = 500      # early stopping patience
BATCH_SIZE    = 16
VAL_FRAC      = 0.2      # fraction of training geometries held out for early stopping
SEED          = 42

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")     # (n_pod, N_geom)
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")     # (n_pod, N_geom)
train_mask = load(DATA_DIR / "r_train_mask.npy")   # (N_geom,) bool
r_values   = load(DATA_DIR / "r_values.npy")

# Keras convention: (samples, features)
r_col = r_values.reshape(-1, 1).astype(float32)                         # (N_geom, 1)
X_in  = column_stack([X_coef_LF.T, r_col]).astype(float32)             # (N_geom, n_pod+1)
Y_out = X_coef_HF.T.astype(float32)                                     # (N_geom, n_pod)

# Extrapolation test set: geometries beyond R_TRAIN_MAX — evaluated after training only
X_extrap = X_in[~train_mask]
Y_extrap = Y_out[~train_mask]

# Within-distribution split for early stopping: random 80/20 from training geometries
X_pool = X_in[train_mask]
Y_pool = Y_out[train_mask]

rng      = default_rng(SEED)
n_pool   = X_pool.shape[0]
n_val    = max(1, int(n_pool * VAL_FRAC))
val_idx  = rng.choice(n_pool, size=n_val, replace=False)
train_idx = [i for i in range(n_pool) if i not in set(val_idx)]

X_train = X_pool[train_idx]
Y_train = Y_pool[train_idx]
X_val   = X_pool[val_idx]
Y_val   = Y_pool[val_idx]

n_train        = X_train.shape[0]
n_in           = X_train.shape[1]    # n_pod + 1  (LF coefs + r)
n_pod          = Y_train.shape[1]

print(f"n_pod        : {n_pod}")
print(f"Train        : {n_train} geometries  (r ≤ {r_values[train_mask].max():.3f} Å, 80%)")
print(f"Val          : {n_val}  geometries  (r ≤ {r_values[train_mask].max():.3f} Å, 20%, for early stopping)")
print(f"Extrap test  : {X_extrap.shape[0]}  geometries  (r >  {r_values[train_mask].max():.3f} Å)")
print()

# ── Normalise (statistics from training set only) ────────────────────────────

X_mean = mean(X_train, axis=0)
X_std  = std(X_train,  axis=0) + 1e-8
Y_mean = mean(Y_train, axis=0)
Y_std  = std(Y_train,  axis=0) + 1e-8

X_train_n  = (X_train  - X_mean) / X_std
X_val_n    = (X_val    - X_mean) / X_std
X_extrap_n = (X_extrap - X_mean) / X_std
Y_train_n  = (Y_train  - Y_mean) / Y_std
Y_val_n    = (Y_val    - Y_mean) / Y_std
Y_extrap_n = (Y_extrap - Y_mean) / Y_std

# ── Build model ───────────────────────────────────────────────────────────────

model = Sequential([
    Dense(N_HIDDEN, activation="relu",
          kernel_regularizer=l2(L2_REG),
          input_shape=(n_in,)),
    Dense(n_pod),
])
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="mse")
model.summary()
print()

# ── Train ─────────────────────────────────────────────────────────────────────

early_stop = EarlyStopping(monitor="val_loss", patience=PATIENCE,
                            restore_best_weights=True, verbose=1)

history = model.fit(
    X_train_n, Y_train_n,
    validation_data=(X_val_n, Y_val_n),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=0,
)

extrap_mse = model.evaluate(X_extrap_n, Y_extrap_n, verbose=0)

print(f"\nFinal train MSE (normalised)  : {history.history['loss'][-1]:.6f}")
print(f"Final val   MSE (normalised)  : {history.history['val_loss'][-1]:.6f}")
print(f"Extrap test MSE (normalised)  : {extrap_mse:.6f}")

# ── Training curve ────────────────────────────────────────────────────────────

plt.figure(figsize=(7, 4))
plt.semilogy(history.history["loss"],     label="train")
plt.semilogy(history.history["val_loss"], label="val (within training range)")
plt.xlabel("Epoch")
plt.ylabel("MSE (normalised)")
plt.title("Training curve")
plt.legend()
plt.tight_layout()
plt.show()

# ── Save model + normalisation scalers ───────────────────────────────────────

model.save(DATA_DIR / "nn_correction.keras")

save(DATA_DIR / "nn_X_mean.npy", X_mean)
save(DATA_DIR / "nn_X_std.npy",  X_std)
save(DATA_DIR / "nn_Y_mean.npy", Y_mean)
save(DATA_DIR / "nn_Y_std.npy",  Y_std)

print(f"\nSaved model   → {DATA_DIR}/nn_correction.keras")
print(f"Saved scalers → {DATA_DIR}/nn_{{X,Y}}_{{mean,std}}.npy")
