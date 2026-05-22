from pathlib import Path
from numpy import load

DATA_DIR = Path(__file__).parent.parent / "Data"

params     = load(DATA_DIR / "params.npy")
train_mask = load(DATA_DIR / "train_mask.npy")

t1_query  = 165.0
t2_query  = 105.0
phi_query = 90.0

for i in range(len(params)):
    if params[i, 0] == t1_query and params[i, 1] == t2_query and params[i, 2] == phi_query:
        tag = "TRAIN" if train_mask[i] else "TEST"
        print(f"t1={params[i,0]:.1f}  t2={params[i,1]:.1f}  phi={params[i,2]:.1f}  →  {tag}  (idx {i})")
        break
