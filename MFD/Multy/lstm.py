from numpy import arange, full, column_stack, array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


def prepare_sequences(X_coef_LF, X_coef_HF, mu_values, n_steps, dt, K):
    inputs, targets = [], []

    for i, mu in enumerate(mu_values):
        lf_block = X_coef_LF[:, i*n_steps : (i+1)*n_steps].T   # (n_steps, n_pod)
        hf_block = X_coef_HF[:, i*n_steps : (i+1)*n_steps].T   # (n_steps, n_pod)

        t      = arange(n_steps) * dt                            # (n_steps,)
        mu_col = full(n_steps, mu)                               # (n_steps,)

        inp = column_stack([t, mu_col, lf_block])                # (n_steps, n_pod+2)

        for start in range(n_steps - K + 1):
            inputs.append(inp[start : start+K])
            targets.append(hf_block[start : start+K])

    return array(inputs), array(targets)   # (n_samples, K, n_pod+2), (n_samples, K, n_pod)


def build_model(K, n_pod, n_units=69):
    model = Sequential([
        LSTM(n_units, return_sequences=True, input_shape=(K, n_pod + 2)),
        Dense(n_pod)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model
