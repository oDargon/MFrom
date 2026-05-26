from pathlib import Path
from numpy import load
from numpy.random import default_rng

from MFD.Multy.lstm import prepare_sequences, build_model
from tensorflow.keras.callbacks import EarlyStopping

# ─── CONFIG ──────────────────────────────────────────────────────────────────

K        = 133
N_UNITS  = 69
T_TRAIN  = 40
DT       = 0.05
N_MU     = 10
EPOCHS   = 200
PATIENCE = 15
SEED     = 42

# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "Data"

X_coef_LF = load(DATA_DIR / "X_coef_LF.npy")
X_coef_HF = load(DATA_DIR / "X_coef_HF.npy")
mu_values = load(DATA_DIR / "mu_values.npy")

n_steps_train = int(T_TRAIN / DT)

print("Preparing sequences...")
X_seq, Y_seq = prepare_sequences(X_coef_LF, X_coef_HF, mu_values, n_steps_train, DT, K)
print(f"  X_seq : {X_seq.shape}")
print(f"  Y_seq : {Y_seq.shape}")

rng      = default_rng(SEED)
n_seq    = X_seq.shape[0]
shuf_idx = rng.permutation(n_seq)
X_seq    = X_seq[shuf_idx]
Y_seq    = Y_seq[shuf_idx]

n_pod = X_coef_HF.shape[0]
model = build_model(K, n_pod, N_UNITS)
model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=PATIENCE,
                            restore_best_weights=True, verbose=1)

model.fit(
    X_seq, Y_seq,
    epochs=EPOCHS,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=2,
)

model.save(DATA_DIR / "lstm.keras")
print(f"\nSaved model → {DATA_DIR}/lstm.keras")
