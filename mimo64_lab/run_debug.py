"""Set breakpoints after each line to inspect inputs, channel estimates and gradients."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimo64_lab.lab import initialize, manifest, load_sample, build_model, losses
from mimo64_lab import settings as S

SAMPLE_INDEX = 0

if __name__ == "__main__":
    root = initialize()
    record = manifest(root)["records"][SAMPLE_INDEX]
    sample = load_sample(root, record)
    model = build_model(S.MODEL_WIDTH, sample["dmrs_symbols"].tolist()).to(S.DEVICE).train()
    loss, nmse = losses(model, sample, record["row"]["modulation"])
    loss.backward()
    print({"loss": float(loss.detach()), "nmse": float(nmse.detach()),
           "input_shape": list(sample["h_ls"].shape), "target_shape": list(sample["h_true"].shape)})
