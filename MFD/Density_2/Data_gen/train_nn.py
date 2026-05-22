from pathlib import Path
from numpy import load, save, float32, mean, std, column_stack, zeros, bool_
from numpy.random import default_rng
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

import matplotlib.pyplot as plt

# ─── CONFIG ──────────────────────────────────────────────────────────────────

N_HIDDEN      = 128
L2_REG        = 1e-3
LEARNING_RATE = 1e-3
EPOCHS        = 10000
PATIENCE      = 500
BATCH_SIZE    = 16
VAL_FRAC      = 0.2
SEED          = 42

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_coef_LF  = load(DATA_DIR / "X_coef_LF.npy")    # (n_pod, N_geom)
X_coef_HF  = load(DATA_DIR / "X_coef_HF.npy")    # (n_pod, N_geom)
train_mask = load(DATA_DIR / "train_mask.npy")    # (N_geom,) bool
params     = load(DATA_DIR / "params.npy")        # (N_geom, 3)  t1, t2, phi

X_in  = column_stack([X_coef_LF.T, params]).astype(float32)   # (N_geom, n_pod+3)
Y_out = X_coef_HF.T.astype(float32)                            # (N_geom, n_pod)

X_test = X_in[~train_mask]
Y_test = Y_out[~train_mask]
X_pool = X_in[train_mask]
Y_pool = Y_out[train_mask]

rng      = default_rng(SEED)
n_pool   = X_pool.shape[0]
n_val    = max(1, int(n_pool * VAL_FRAC))
val_idxs = rng.choice(n_pool, size=n_val, replace=False)

val_mask           = zeros(n_pool, dtype=bool_)
val_mask[val_idxs] = True

X_train = X_pool[~val_mask]
Y_train = Y_pool[~val_mask]
X_val   = X_pool[val_mask]
Y_val   = Y_pool[val_mask]

n_train = X_train.shape[0]
n_in    = X_train.shape[1]   # n_pod + 3  (LF coefs + t1, t2, phi)
n_pod   = Y_train.shape[1]

print(f"n_pod  : {n_pod}")
print(f"Train  : {n_train}")
print(f"Val    : {n_val}")
print(f"Test   : {X_test.shape[0]}")
print()

# ── Normalise (statistics from training set only) ─────────────────────────────

X_mean = mean(X_train, axis=0)
X_std  = std(X_train,  axis=0) + 1e-8
Y_mean = mean(Y_train, axis=0)
Y_std  = std(Y_train,  axis=0) + 1e-8

X_train_n = (X_train - X_mean) / X_std
X_val_n   = (X_val   - X_mean) / X_std
X_test_n  = (X_test  - X_mean) / X_std
Y_train_n = (Y_train - Y_mean) / Y_std
Y_val_n   = (Y_val   - Y_mean) / Y_std
Y_test_n  = (Y_test  - Y_mean) / Y_std

# ── Build model ───────────────────────────────────────────────────────────────

model = Sequential([
    Dense(N_HIDDEN, activation="relu",
          kernel_regularizer=l2(L2_REG),
          input_shape=(n_in,)),
    Dense(N_HIDDEN, activation="relu",
          kernel_regularizer=l2(L2_REG)),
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

test_mse = model.evaluate(X_test_n, Y_test_n, verbose=0)

print(f"\nFinal train MSE (normalised) : {history.history['loss'][-1]:.6f}")
print(f"Final val   MSE (normalised) : {history.history['val_loss'][-1]:.6f}")
print(f"Test        MSE (normalised) : {test_mse:.6f}")

# ── Training curve ────────────────────────────────────────────────────────────

plt.figure(figsize=(7, 4))
plt.semilogy(history.history["loss"],     label="train")
plt.semilogy(history.history["val_loss"], label="val")
plt.xlabel("Epoch")
plt.ylabel("MSE (normalised)")
plt.title("Training curve")
plt.legend()
plt.tight_layout()
plt.show()

# ── Save ──────────────────────────────────────────────────────────────────────

model.save(DATA_DIR / "nn_correction.keras")

save(DATA_DIR / "nn_X_mean.npy", X_mean)
save(DATA_DIR / "nn_X_std.npy",  X_std)
save(DATA_DIR / "nn_Y_mean.npy", Y_mean)
save(DATA_DIR / "nn_Y_std.npy",  Y_std)

print(f"\nSaved model   → {DATA_DIR}/nn_correction.keras")
print(f"Saved scalers → {DATA_DIR}/nn_{{X,Y}}_{{mean,std}}.npy")
