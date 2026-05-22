from numpy import load, hstack, linspace, int32, sqrt
from numpy.random import permutation
from pod import compute_pod, pod_project, lift_lf_to_hf
from lstm import prepare_sequences, build_model
from tensorflow.keras.callbacks import EarlyStopping

# --- parameters ---
N_lf, N_hf   = 32, 100
dt            = 0.05
T_train       = 40
n_steps_train = int(T_train / dt)   # 800
K             = 133
n_units       = 69
mu_values     = linspace(0.5, 1.5, 10)

# --- load data ---
print("Loading data...")
X_lf_all = load("lf_snapshots_all.npy")
X_hf_all = load("hf_snapshots_all.npy")
print(f"  LF: {X_lf_all.shape},  HF: {X_hf_all.shape}")

# --- keep only T_train window per mu ---
n_steps_full = int(80 / dt)
train_cols   = hstack([list(range(i*n_steps_full, i*n_steps_full + n_steps_train))
                       for i in range(len(mu_values))])
X_lf_train = X_lf_all[:, train_cols]
X_hf_train = X_hf_all[:, train_cols]

# --- lift LF to HF resolution ---
print("Lifting LF to HF resolution...")
X_lf_lifted = lift_lf_to_hf(X_lf_train, N_lf, N_hf)

# --- POD on HF ---
print("Computing POD...")
U_tilde, sigma, n_pod = compute_pod(X_hf_train, n_components=9)
print(f"  n_pod = {n_pod}")

# --- project both onto POD basis ---
print("Projecting onto POD basis...")
X_coef_HF = pod_project(U_tilde, X_hf_train)
X_coef_LF = pod_project(U_tilde, X_lf_lifted)

# --- prepare sequences ---
print("Preparing sequences...")
X_train, y_train = prepare_sequences(X_coef_LF, X_coef_HF, mu_values,
                                     n_steps_train, dt, K)
print(f"  X_train: {X_train.shape},  y_train: {y_train.shape}")
idx      = permutation(len(X_train))
X_train  = X_train[idx]
y_train  = y_train[idx]

# --- build and train ---
model = build_model(K, n_pod, n_units)
es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
model.fit(X_train, y_train, epochs=200, batch_size=32, validation_split=0.1,
          callbacks=[es], verbose=2)

model.save("lstm.keras")
print("Model saved.")
