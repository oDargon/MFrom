from numpy import load, linspace, arange, full, column_stack, newaxis, hstack
from numpy.linalg import norm
from numpy.random import randint, seed
from pod import compute_pod, pod_project, pod_reconstruct, lift_lf_to_hf
from tensorflow.keras.models import load_model

N_lf, N_hf   = 32, 100
dt            = 0.05
T_train       = 40
n_steps_train = int(T_train / dt)
n_steps_full  = int(80 / dt)
K             = 133
mu_values     = linspace(0.5, 1.5, 10)

X_lf_all = load("lf_snapshots_all.npy")
X_hf_all = load("hf_snapshots_all.npy")

train_cols = hstack([list(range(i*n_steps_full, i*n_steps_full + n_steps_train))
                     for i in range(len(mu_values))])
U_tilde, _, _ = compute_pod(X_hf_all[:, train_cols], n_components=9)

model = load_model("lstm.keras")


def relative_error(x_ref, x_pred):
    return 100.0 * norm(x_ref - x_pred) / norm(x_ref)


def predict_single(mu_idx, t_idx):
    X_lf_mu     = X_lf_all[:, mu_idx*n_steps_full : (mu_idx+1)*n_steps_full]
    X_lf_lifted = lift_lf_to_hf(X_lf_mu, N_lf, N_hf)
    X_coef_LF   = pod_project(U_tilde, X_lf_lifted)   # (n_pod, n_steps_full)

    t_window   = arange(t_idx - K + 1, t_idx + 1) * dt
    mu_col     = full(K, mu_values[mu_idx])
    lf_window  = X_coef_LF[:, t_idx - K + 1 : t_idx + 1].T   # (K, n_pod)

    inp        = column_stack([t_window, mu_col, lf_window])[newaxis]  # (1, K, n_pod+2)
    coef_pred  = model.predict(inp, verbose=0)[0, -1, :]               # (n_pod,) last timestep

    x_lf_raw   = X_lf_lifted[:, t_idx]
    x_lstm     = pod_reconstruct(U_tilde, coef_pred[:, newaxis]).ravel()
    return x_lf_raw, x_lstm


seed(42)
n_test     = 10
mu_indices = randint(0, len(mu_values), n_test)
t_indices  = randint(n_steps_train, n_steps_full, n_test)

print(f"{'mu':>6}  {'t':>6}  {'err_LF%':>10}  {'err_LSTM%':>10}")
print("-" * 40)

for mu_idx, t_idx in zip(mu_indices, t_indices):
    x_hf_ref          = X_hf_all[:, mu_idx*n_steps_full + t_idx]
    x_lf_raw, x_lstm  = predict_single(mu_idx, t_idx)

    print(f"{mu_values[mu_idx]:>6.3f}  {t_idx*dt:>6.2f}  "
          f"{relative_error(x_hf_ref, x_lf_raw):>10.2f}  "
          f"{relative_error(x_hf_ref, x_lstm):>10.2f}")
