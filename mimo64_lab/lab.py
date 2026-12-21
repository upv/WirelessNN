"""Streaming 64-RX laboratory with grouped splits and transport-block evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import os
import random
import uuid
from collections import defaultdict

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from mimo64_lab import settings as S
from mimo64_lab.model import build_model
from denoiserx_lab.workflow import capture, configure
from wp_study.core import DEFAULT, checksum, digest, plan, read_json, write_json, wilson, config
from wp_study.locking import lock
from wp_study.physics import channel, environment


def specification():
    if S.PROFILE not in ("smoke", "large"):
        raise ValueError("PROFILE must be smoke or large")
    smoke = S.PROFILE == "smoke"
    cfg = json.loads(json.dumps(DEFAULT))
    cfg.update(seed=S.SEED, num_rx_ant=64, num_prb=16, fft_size=256,
               channels=["cdl-c"] if smoke else S.CHANNELS,
               scenarios=["2UE4L"], estimators=["ls_lin"],
               modulations=["qpsk"] if smoke else S.MODULATIONS,
               drops_per_cell=3 if smoke else S.DROPS_PER_FAMILY)
    if cfg["drops_per_cell"] < 3:
        raise ValueError("At least three channel drops per family are required")
    snrs = [0.] if smoke else S.SNR_DB
    slots = 1 if smoke else S.SLOTS_PER_SHARD
    if not snrs or not np.isfinite(snrs).all() or len(set(snrs)) != len(snrs):
        raise ValueError("SNR values must be finite, nonempty and unique")
    if type(slots) is not int or slots < 1:
        raise ValueError("SLOTS_PER_SHARD must be a positive integer")
    return dict(schema=1, config=cfg, snrs=snrs, slots=slots)


def initialize():
    configure(S.DEVICE)
    root = S.RUN
    if root.is_symlink():
        raise ValueError("RUN must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("workers.lock", ".workers.lock", ".writer.recovery"):
        if (root / name).exists() or (root / name).is_symlink():
            raise RuntimeError(f"Protected ownership marker: {name}")
    return root


def check_spec(root):
    spec = specification()
    path = root / "spec.json"
    if path.exists() and read_json(path) != spec:
        raise ValueError("Settings differ from saved bank; select a new RUN directory")
    write_json(path, spec)
    write_json(root / "channel_config.json", spec["config"])
    config(root / "channel_config.json")
    return spec


def rows_with_split(cfg):
    # Assignment is by drop, shared across every modulation and SNR of a channel.
    groups = {}
    counts = defaultdict(int)
    for row in plan(cfg):
        if row["channel_id"] not in groups:
            index = counts[row["channel"]]
            counts[row["channel"]] += 1
            groups[row["channel_id"]] = "val" if index % 10 == 0 else "test" if index % 10 == 1 else "train"
        yield row, groups[row["channel_id"]]


def save_npz(path, tensors):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{k: v.detach().cpu().numpy() for k, v in tensors.items()})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def generate(dataset=True):
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        spec = check_spec(root)
        records = []
        for row, split in rows_with_split(spec["config"]):
            sim, meta = channel(spec["config"], row, root)
            if not dataset:
                continue
            folder = root / "samples"
            folder.mkdir(exist_ok=True)
            effective = root / "channels" / row["channel_id"] / "effective.npz"
            effective_meta = effective.with_suffix(".meta.json")
            if effective_meta.exists():
                if checksum(effective) != read_json(effective_meta)["sha256"]:
                    raise ValueError("Effective channel checksum mismatch")
            else:
                save_npz(effective, {"h_true": sim.true_channel(sim.h_frozen)})
                write_json(effective_meta, dict(sha256=checksum(effective)))
            for snr in spec["snrs"]:
                key = digest([row["id"], snr, spec["slots"]])[:24]
                path = folder / f"{key}.npz"
                sidecar = path.with_suffix(".meta.json")
                if sidecar.exists():
                    rec = read_json(sidecar)
                    if checksum(path) != rec["sha256"]:
                        raise ValueError(f"Sample checksum mismatch: {path.name}")
                else:
                    seed = int(key[:8], 16) % (2**31-1)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    import sionna.phy
                    sionna.phy.config.seed = seed
                    sample = capture(sim, spec["slots"], snr)
                    sample.pop("h_true")
                    save_npz(path, sample)
                    rec = dict(file=str(path.relative_to(root)), sha256=checksum(path),
                               effective=str(effective.relative_to(root)),
                               effective_sha256=read_json(effective_meta)["sha256"],
                               row=row, split=split, snr_db=snr, slots=spec["slots"],
                               channel_sha256=meta["sha256"], seed=seed)
                    write_json(sidecar, rec)
                records.append(rec)
                print(f"{split}: {row['channel']} {row['modulation']} SNR={snr}; shards={len(records)}", flush=True)
        if dataset:
            write_json(root / "manifest.json", dict(spec=spec, records=records, complete=True, environment=environment()))
        size = sum(p.stat().st_size for p in root.rglob("*.npz"))
        print(f"Saved arrays: {size / 2**20:.1f} MiB", flush=True)
    return root


def load_sample(root, record):
    result = {}
    for key, sha in (("file", "sha256"), ("effective", "effective_sha256")):
        path = root / record[key]
        if checksum(path) != record[sha]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            result.update({k: torch.as_tensor(v.copy(), device=S.DEVICE) for k, v in data.items()})
    return result


def estimate(net, sample):
    from experiments.ce_zoo.models import to_input
    h = sample["h_ls"]
    x, scale = to_input(h.reshape(-1, *h.shape[-2:]))
    outputs = []
    for chunk in x.split(S.SLICE_CHUNK):
        out = checkpoint(net, chunk, use_reentrant=False) if net.training else net(chunk)
        outputs.append(torch.complex(out[:, 0], out[:, 1]))
    result = torch.cat(outputs) * scale[:, None, None]
    return result.reshape(*h.shape[:-2], *result.shape[-2:])


def equalize(h_hat, sample):
    """Unbiased white-noise LMMSE using streams x streams solves (4 x 4)."""
    b, _, r, u, l, t, f = h_hat.shape
    h = h_hat[:, 0].permute(0, 4, 5, 1, 2, 3).reshape(b, t, f, r, u*l)
    y = sample["y"][:, 0].permute(0, 2, 3, 1)
    no = sample["noise_var"]
    eye = torch.eye(u*l, device=h.device, dtype=h.dtype)
    gram = h.mH @ h + no * eye
    inv = torch.linalg.solve(gram, eye.expand_as(gram))
    gain = (1 - no * inv.diagonal(dim1=-2, dim2=-1).real).clamp_min(1e-6)
    x = (torch.linalg.solve(gram, (h.mH @ y.unsqueeze(-1))).squeeze(-1) / gain)
    var = (1 / gain - 1).clamp_min(1e-8)
    x = x.permute(0, 3, 1, 2).reshape(b, u, l, t*f)
    var = var.permute(0, 3, 1, 2).reshape(b, u, l, t*f)
    mask = sample["data_mask"].reshape(u, l, t*f)
    indices = torch.stack([torch.stack([torch.where(mask[i,j])[0] for j in range(l)]) for i in range(u)])
    indices = indices[None].expand(b, -1, -1, -1)
    return x.gather(-1, indices), var.gather(-1, indices)


def losses(net, sample, modulation):
    from nr_ul_sim.losses import complex_bce
    h = estimate(net, sample)
    nmse = (h-sample["h_true"]).abs().square().mean() / sample["h_true"].abs().square().mean().clamp_min(1e-8)
    if S.LOSS == "nmse":
        return nmse, nmse
    if S.LOSS != "bce":
        raise ValueError("LOSS must be bce or nmse")
    x, var = equalize(h, sample)
    return complex_bce(x, sample["x_data"], modulation=modulation, noise_var=var), nmse


def manifest(root):
    data = read_json(root / "manifest.json")
    if not data["complete"] or data["spec"] != specification():
        raise ValueError("Complete matching dataset required")
    return data


def train():
    if S.EPOCHS < 1 or S.SLICE_CHUNK < 1 or S.LEARNING_RATE <= 0:
        raise ValueError("Positive epochs, chunk size and learning rate required")
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        data = manifest(root)
        train_rows = [r for r in data["records"] if r["split"] == "train"]
        val_rows = [r for r in data["records"] if r["split"] == "val"]
        torch.manual_seed(S.SEED)
        first = load_sample(root, train_rows[0])
        dmrs = first["dmrs_symbols"].tolist()
        net = build_model(S.MODEL_WIDTH, dmrs).to(S.DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=S.LEARNING_RATE)
        output = root / "training" / uuid.uuid4().hex[:12]
        output.mkdir(parents=True)
        write_json(output / "training_config.json", dict(epochs=S.EPOCHS, learning_rate=S.LEARNING_RATE,
                   loss=S.LOSS, model_width=S.MODEL_WIDTH, slice_chunk=S.SLICE_CHUNK,
                   dataset_manifest_sha256=checksum(root / "manifest.json"), environment=environment()))
        history, best = [], float("inf")
        for epoch in range(S.EPOCHS):
            net.train()
            order = list(train_rows)
            random.Random(S.SEED + epoch).shuffle(order)
            total = 0.
            for row in order:
                optimizer.zero_grad(set_to_none=True)
                loss, _ = losses(net, load_sample(root, row), row["row"]["modulation"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach())
            net.eval()
            with torch.no_grad():
                val = sum(float(losses(net, load_sample(root, row), row["row"]["modulation"])[0]) for row in val_rows) / len(val_rows)
            metrics = dict(epoch=epoch+1, train_loss=total/len(order), val_loss=val)
            history.append(metrics)
            write_json(output / "history.json", history)
            print(metrics, flush=True)
            if val < best:
                best = val
                tmp = output / "best.tmp"
                torch.save(dict(state_dict=net.state_dict(), width=S.MODEL_WIDTH, dmrs=dmrs,
                                loss=S.LOSS, spec=data["spec"], epoch=epoch+1), tmp)
                tmp.replace(output / "best.pt")
        write_json(root / "latest_training.json", dict(directory=str(output.relative_to(root))))
        return output


def channel_error_energy(h_hat, h_true, batch_size):
    """Per-UE error/reference energy over slots, RX, layers and the occupied grid."""
    reference = h_true.expand(batch_size, *h_true.shape[1:])
    prediction = h_hat.expand_as(reference)
    axes = (0, 1, 2, 4, 5, 6)
    return ((prediction-reference).abs().square().double().sum(dim=axes),
            reference.abs().square().double().sum(dim=axes))


@torch.no_grad()
def evaluate():
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        data = manifest(root)
        training = root / read_json(root / "latest_training.json")["directory"]
        ckpt = torch.load(training / "best.pt", map_location=S.DEVICE, weights_only=True)
        if ckpt["spec"] != data["spec"]:
            raise ValueError("Checkpoint dataset specification mismatch")
        net = build_model(ckpt["width"], ckpt["dmrs"]).to(S.DEVICE).eval()
        net.load_state_dict(ckpt["state_dict"])
        records = [r for r in data["records"] if r["split"] == "test"]
        if S.EVAL_MAX_SHARDS is not None:
            if S.EVAL_MAX_SHARDS < 1:
                raise ValueError("EVAL_MAX_SHARDS must be positive or None")
            records = records[:S.EVAL_MAX_SHARDS]
        counts, energies = {}, {}
        for row in records:
            sample = load_sample(root, row)
            sim, _ = channel(data["spec"]["config"], row["row"], root, create=False)
            left, right = sim.cfg.guard_carriers
            y = torch.nn.functional.pad(sample["y"], (left, right))
            ls, err = sim.rx.estimate(y, sample["noise_var"], "ls_lin")
            for name, h, variance in (("perfect", sample["h_true"], 0.), ("ls_lin", ls, err),
                                      ("model", estimate(net, sample), 0.)):
                bits = sim.rx.decode(y, h, variance, sample["noise_var"], "lmmse")
                wrong = (bits != sample["payload_bits"]).any(dim=-1)
                error_energy, reference_energy = channel_error_energy(h, sample["h_true"], wrong.shape[0])
                for ue in range(wrong.shape[1]):
                    key = (row["row"]["channel"], row["row"]["modulation"], row["snr_db"], name, ue)
                    value = counts.setdefault(key, [0, 0])
                    value[0] += int(wrong[:, ue].sum())
                    value[1] += wrong.shape[0]
                    energy = energies.setdefault(key, [0., 0.])
                    energy[0] += float(error_energy[ue])
                    energy[1] += float(reference_energy[ue])
            print(f"Decoded held-out shard {row['file']}", flush=True)
        metrics = [dict(channel=k[0], modulation=k[1], snr_db=k[2], estimator=k[3], ue=k[4],
                        errors=v[0], blocks=v[1], bler=v[0]/v[1], interval95=wilson(*v)) for k,v in counts.items()]
        nmse_metrics = []
        for key, (error, reference) in energies.items():
            if reference <= 0:
                raise ValueError("NMSE requires positive reference channel energy")
            nmse = error / reference
            nmse_metrics.append(dict(channel=key[0], modulation=key[1], snr_db=key[2], estimator=key[3],
                                     ue=key[4], nmse=nmse, nmse_db=10*float(np.log10(nmse)) if nmse > 0 else None,
                                     error_energy=error, reference_energy=reference))
        output = root / "evaluation" / uuid.uuid4().hex[:12]
        output.mkdir(parents=True)
        write_json(output / "bler.json", dict(metrics=metrics, evaluated_shards=len(records),
                   available_test_shards=sum(r["split"] == "test" for r in data["records"]),
                   checkpoint_sha256=checksum(training / "best.pt"), environment=environment()))
        write_json(output / "nmse.json", dict(metrics=nmse_metrics, evaluated_shards=len(records),
                   checkpoint_sha256=checksum(training / "best.pt"),
                   definition="Sum squared channel error / sum reference energy, per UE, across all occupied REs",
                   zero_nmse_db="null represents negative infinity", plot_floor_db=-120.))
        import csv
        with (output / "bler.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)
        with (output / "nmse.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(nmse_metrics[0]))
            writer.writeheader()
            writer.writerows(nmse_metrics)
        import matplotlib.pyplot as plt
        for family, modulation in sorted({(m["channel"], m["modulation"]) for m in metrics}):
            fig, ax = plt.subplots(figsize=(7, 4))
            for name in ("perfect", "ls_lin", "model"):
                for ue in range(2):
                    curve = sorted((m for m in metrics if m["channel"] == family and
                                   m["modulation"] == modulation and m["estimator"] == name and m["ue"] == ue),
                                   key=lambda m: m["snr_db"])
                    if curve:
                        ax.plot([m["snr_db"] for m in curve], [m["bler"] for m in curve],
                                marker="o", label=f"{name} UE{ue}")
            ax.axhline(.1, color="gray", linestyle=":")
            ax.set(xlabel="SNR (dB), per-UE transmit power normalization", ylabel="Transport-block error rate",
                   ylim=(-.02, 1.02), title=f"{family} / {modulation}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(output / f"bler_{family}_{modulation}.png")
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7, 4))
            for name in ("perfect", "ls_lin", "model"):
                for ue in range(2):
                    curve = sorted((m for m in nmse_metrics if m["channel"] == family and
                                   m["modulation"] == modulation and m["estimator"] == name and m["ue"] == ue),
                                   key=lambda m: m["snr_db"])
                    if curve:
                        ax.plot([m["snr_db"] for m in curve],
                                [max(-120., m["nmse_db"]) if m["nmse_db"] is not None else -120. for m in curve],
                                marker="o", linestyle="--" if ue else "-", label=f"{name} UE{ue}")
            ax.set(xlabel="SNR (dB), per-UE transmit power normalization", ylabel="NMSE (dB)",
                   title=f"{family} / {modulation}\nDisplay floor: -120 dB; perfect CSI has zero error")
            ax.grid(True, alpha=.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(output / f"nmse_{family}_{modulation}.png")
            plt.close(fig)
        (output / "REPORT.md").write_text("# Held-out BLER and NMSE evaluation\n\n"
            f"Decoded {len(records)} saved shards, using identical slots for perfect CSI, linear LS and model.\n\n"
            "See bler.csv and bler.json for per-UE transport-block errors and Wilson intervals. "
            "See nmse.csv, nmse.json and nmse_*.png for every estimator's per-UE channel NMSE. "
            "NMSE is total squared error divided by total reference energy across slots, RX ports, layers "
            "and all occupied resource elements, including pilots. Perfect CSI has exactly zero NMSE; "
            "its dB value is negative infinity (null in JSON, blank in CSV). "
            "NMSE plots clip values below -120 dB for display only.\n\n"
            "Model decoding assumes zero CSI error variance; the BCE equalizer uses thermal noise only. "
            "This is an initial receiver baseline, not a calibrated uncertainty model. "
            "Small smoke runs validate execution, not BLER accuracy. Intervals describe slot trials; "
            "they do not quantify uncertainty across channel populations.\n")
        print(f"Report: {output / 'REPORT.md'}", flush=True)
    # Display after releasing the writer lock so open windows cannot block another run.
    from mimo64_lab.plots import show_results
    show_results(output, show=S.SHOW_PLOTS)
    return output
