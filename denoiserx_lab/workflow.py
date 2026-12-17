"""Channel generation, full-slot BCE samples, differentiable debugging and statistics."""
from pathlib import Path
import json
import os
import numpy as np
import torch
from wp_study.core import config, plan, write_json, checksum
from wp_study.physics import channel
from .outputs import disjoint, output_directory, source_lock


def configure(device):
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["WP_STUDY_DEVICE"] = device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")


def generate_channels(config_path, output, device="cpu", existing="reuse"):
    configure(device)
    cfg = config(config_path)
    disjoint(output, config_path)
    with output_directory(output, "channels", existing) as root:
        seen = set()
        for row in plan(cfg):
            if row["channel_id"] not in seen:
                channel(cfg, row, root)
                seen.add(row["channel_id"])
        write_json(root / "config.json", cfg)
    return root


@torch.no_grad()
def capture(sim, batch_size, snr_db):
    from nr_ul_sim.paper_ce import BlockEstimator
    from nr_ul_sim.pusch import strip_guard_subcarriers
    tx = sim.transmitter
    captured = {}
    def save(name):
        def hook(module, inputs, output):
            captured[name] = output.detach().clone()
        return hook
    hooks = [tx._layer_mapper.register_forward_hook(save("x_data")),
             tx._tb_encoder.register_forward_hook(save("coded_bits"))]
    try:
        slot = sim.generate_slot(batch_size, snr_db, 0.)
    finally:
        for hook in hooks:
            hook.remove()
    front = BlockEstimator(tx.resource_grid, sim.cfg.resolved_dmrs_length,
                           sim.cfg.dmrs_additional_position,
                           sim.cfg.num_cdm_groups_without_data)
    blocks, variance = front.blocks(slot["y"], torch.as_tensor(slot["no"], device=sim.device))
    from nr_ul_sim.losses import constellation
    points, labels = constellation(sim.cfg.modulation)
    nearest = (captured["x_data"].unsqueeze(-1) - points.to(sim.device)).abs().argmin(-1)
    captured["data_bits"] = labels.to(sim.device)[nearest]
    return dict(**captured, payload_bits=slot["b"],
                y=strip_guard_subcarriers(slot["y"], sim.cfg.guard_carriers),
                h_true=sim.true_channel(slot["h"]), h_ls=blocks,
                ls_variance=variance, noise_var=torch.as_tensor(slot["no"], device=sim.device),
                data_mask=tx.pilot_pattern.mask == 0,
                dmrs_symbols=torch.as_tensor(sim.rx.dmrs_syms, device=sim.device))


def generate_dataset(config_path, channels, output, snrs=(0., 10., 20.), batch_size=2, device="cpu", existing="error"):
    configure(device)
    if batch_size < 1 or not snrs or not np.isfinite(snrs).all():
        raise ValueError("Positive batch size and finite SNR values are required")
    cfg = config(config_path)
    disjoint(output, config_path, channels)
    with source_lock(channels), output_directory(output, "dataset", existing) as root:
        records = []
        seen = set()
        for row in plan(cfg):
            key = (row["channel_id"], row["modulation"])
            if key in seen:
                continue
            seen.add(key)
            sim, meta = channel(cfg, row, channels, create=False)
            for snr in snrs:
                tensors = capture(sim, batch_size, float(snr))
                path = root / f"sample_{len(records):06d}.npz"
                np.savez_compressed(path, **{k: v.cpu().numpy() for k, v in tensors.items()})
                records.append(dict(file=path.name, sha256=checksum(path), channel_id=key[0],
                                    channel_sha256=meta["sha256"], modulation=key[1],
                                    scenario=row["scenario"], snr_db=float(snr), slots=batch_size))
                write_json(root / "manifest.json", dict(schema=1, complete=False, config=cfg, records=records))
        write_json(root / "manifest.json", dict(schema=1, complete=True, config=cfg, records=records))
    return root


def debug_sample(dataset, index=0, device="cpu", checkpoint=None):
    """Return live tensors, network and gradients for IDE variable inspection."""
    configure(device)
    from experiments.ce_zoo.models import DenoiseRx, from_checkpoint, to_input
    from nr_ul_sim.losses import complex_bce
    from sionna.phy.mimo import lmmse_equalizer
    root = Path(dataset)
    with source_lock(root):
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("schema") != 1 or not manifest.get("complete"):
            raise ValueError("Expected a complete schema-1 dataset")
        record = manifest["records"][index]
        path = root / record["file"]
        if checksum(path) != record["sha256"]:
            raise ValueError("Dataset checksum mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            sample = {k: torch.as_tensor(v.copy(), device=device) for k, v in arrays.items()}
    dmrs = tuple(sample["dmrs_symbols"].tolist())
    net = (from_checkpoint(torch.load(checkpoint, map_location=device, weights_only=True))
           if checkpoint else DenoiseRx(nd=len(dmrs), dmrs=dmrs))
    if not isinstance(net, DenoiseRx) or tuple(net.config["dmrs"]) != dmrs:
        raise ValueError("Expected a DenoiseRx checkpoint with matching DMRS")
    net = net.to(device).train()
    h_ls = sample["h_ls"]
    inputs, scale = to_input(h_ls.reshape(-1, *h_ls.shape[-2:]))
    prediction = net(inputs)  # Deliberately avoid the inference-only estimate_slices helper.
    h_hat = (torch.complex(prediction[:, 0], prediction[:, 1]) * scale[:, None, None]).reshape(
        *h_ls.shape[:-2], prediction.shape[-2], prediction.shape[-1])
    # [B,1,R,U,L,T,F] -> [B,T,F,R,U*L]
    b, _, r, u, l, t, f = h_hat.shape
    h = h_hat[:, 0].permute(0, 4, 5, 1, 2, 3).reshape(b, t, f, r, u*l)
    y = sample["y"][:, 0].permute(0, 2, 3, 1)
    covariance = sample["noise_var"] * torch.eye(r, device=device, dtype=h.dtype)
    x_grid, no_eff = lmmse_equalizer(y, h, covariance.expand(b, t, f, r, r))
    x_grid = x_grid.permute(0, 3, 1, 2).reshape(b, u, l, t*f)
    no_eff = no_eff.permute(0, 3, 1, 2).reshape(b, u, l, t*f)
    mask = sample["data_mask"].reshape(u, l, t*f)
    indices = torch.stack([torch.stack([torch.where(mask[i, j])[0] for j in range(l)]) for i in range(u)])
    indices = indices.unsqueeze(0).expand(b, -1, -1, -1)
    x_hat = torch.gather(x_grid, -1, indices)
    variance = torch.gather(no_eff, -1, indices).clamp_min(1e-8)
    loss = complex_bce(x_hat, sample["x_data"], modulation=record["modulation"], noise_var=variance)
    loss.backward()
    gradients = {name: p.grad for name, p in net.named_parameters() if p.grad is not None}
    if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients.values()):
        raise RuntimeError("Nonfinite loss or missing/nonfinite gradients")
    metrics = dict(bce=float(loss.detach()), nmse=float(((h_hat-sample["h_true"]).abs().square().mean() /
                   sample["h_true"].abs().square().mean()).detach()),
                   gradient_norm=float(torch.stack([g.norm() for g in gradients.values()]).norm()))
    print(json.dumps(metrics, indent=2))
    return dict(sample=sample, model=net, inputs=inputs, h_hat=h_hat, x_hat=x_hat,
                effective_noise=variance, loss=loss, gradients=gradients, metrics=metrics)


def channel_statistics(channels, output, existing="error"):
    """Describe each normalized full OFDM grid; correlation is not centered covariance."""
    import matplotlib.pyplot as plt
    disjoint(output, channels)
    with source_lock(channels), output_directory(output, "statistics", existing) as root:
        reports = []
        for path in sorted(Path(channels).glob("channels/*/channel.npz")):
            meta = json.loads(path.with_suffix(".json").read_text())
            if checksum(path) != meta["sha256"]:
                raise ValueError(f"Channel checksum mismatch: {path.name}")
            with np.load(path, allow_pickle=False) as data:
                h = data["h"]
            def correlation(axis):
                values = []
                for lag in range(h.shape[axis]):
                    a = np.take(h, range(h.shape[axis]-lag), axis=axis)
                    b = np.take(h, range(lag, h.shape[axis]), axis=axis)
                    values.append(float(abs(np.mean(a*b.conj())) / np.sqrt(np.mean(abs(a)**2)*np.mean(abs(b)**2))))
                return values
            power = abs(h)**2
            fc, tc = correlation(-1), correlation(-2)
            rx = np.moveaxis(h, 2, 0).reshape(h.shape[2], -1)
            covariance = rx @ rx.conj().T / rx.shape[1]
            eig = np.linalg.eigvalsh(covariance).clip(0)
            report = dict(channel_id=meta["channel_id"], channel=meta["channel"],
                          mean_power=float(power.mean()), power_std=float(power.std()),
                          power_quantiles=np.quantile(power, [.01, .1, .5, .9, .99]).tolist(),
                          frequency_correlation=fc, symbol_correlation=tc,
                          rx_covariance_eigenvalues=eig.tolist(), **meta["features"])
            reports.append(report)
            fig, ax = plt.subplots(1, 2, figsize=(9, 3))
            ax[0].plot(np.arange(len(fc))*meta["generation_spec"]["grid"]["subcarrier_spacing_khz"], fc)
            ax[0].set(xlabel="Frequency separation (kHz)", ylabel="Normalized correlation magnitude")
            ax[1].plot(tc)
            ax[1].set(xlabel="OFDM symbol lag", ylabel="Normalized correlation magnitude")
            fig.tight_layout()
            fig.savefig(root / f"{meta['channel_id']}.png")
            plt.close(fig)
        if not reports:
            raise ValueError("No channel artifacts found")
        write_json(root / "statistics.json", reports)
        (root / "README.md").write_text("# Channel statistics\n\nFull FFT-grid uncentered correlations and RX second-moment eigenvalues.\n"
            "Power is normalized per UE; it is not absolute path loss.\n"
            "Delay features come from the stored CIR metadata. A single slot does not establish long-term coherence time.\n")
    return reports
