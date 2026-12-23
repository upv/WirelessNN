"""Channel generation, full-slot BCE samples, differentiable debugging and statistics.

Laboratory for training and debugging the DenoiseRx channel estimator
(EqDeepRx DenoiseNN, arXiv 2602.11834, ``experiments.ce_zoo.models``) on whole
PUSCH slots with a bit-wise BCE loss after LMMSE equalisation. It reuses the
frozen channels of :mod:`wp_study`: the same configuration file, plan and
``channels/<channel_id>/channel.{npz,json}`` artifacts.

Pipeline (each step is a locked, separate output directory, see
:mod:`denoiserx_lab.outputs`):

1. :func:`generate_channels`: channel bank, one frozen OFDM channel per planned
   channel group (``wp_study.physics.channel``).
2. :func:`generate_dataset`: for every (channel, modulation) and SNR, transmit
   a batch of slots over the frozen channel (:func:`capture`) and store the
   received grid, the transmitted data symbols and bits, the true effective
   channel and the CDM-despread LS pilot estimates as ``sample_*.npz``, listed
   in ``manifest.json`` with checksums.
3. :func:`debug_sample`: load one sample and run DenoiseRx -> LMMSE -> BCE
   with autograd, returning every intermediate tensor and the gradients for
   inspection in an IDE.
4. :func:`channel_statistics`: power, frequency/time correlation and RX
   second-moment eigenvalues of every saved channel, with plots.

Axis names (as in the project-wide notation):
    B   slots of one dataset record
    RX  gNB receive antennas
    UE  scheduled users
    L   layers per UE
    D   DMRS symbols in the slot
    M   despread DMRS blocks per DMRS symbol (one per 4 subcarriers)
    T   OFDM symbols in the slot
    F   used subcarriers, F = 12 · num_prb
    N   flattened (B, 1, RX, UE, L) estimation slices
"""

from pathlib import Path
import json
import os

import numpy as np
import torch

from wp_study.core import config, plan, write_json, checksum
from wp_study.physics import channel
from .outputs import disjoint, output_directory, source_lock


def configure(device):
    """Select the compute device for the wp_study simulator (env WP_STUDY_DEVICE).

    "cpu" also hides CUDA (CUDA_VISIBLE_DEVICES=""); "cuda" fails early if
    CUDA is unavailable.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["WP_STUDY_DEVICE"] = device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")


def generate_channels(config_path, output, device="cpu", existing="reuse"):
    """Create (or complete) a channel bank: one frozen channel per planned channel group.

    With ``existing="reuse"`` channels already in the bank are verified and
    kept, so an interrupted bank can be completed. ``config.json`` (the
    validated configuration) is written last.

    Returns:
        the bank directory.
    """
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
    """Transmit one batch, keep TX internals, and form the LS pilot front end.

    Returns tensors for one dataset record. `y` is stripped to used subcarriers.

    Args:
        sim: frozen-channel simulator of one (channel, modulation).
        batch_size: slots B in the record.
        snr_db: SNR; N0 = 10^(−SNR_dB/10) per RX antenna and RE.

    Returns:
        dict of tensors:
        x_data [B, UE, L, data RE] complex: layer-mapped data symbols;
        coded_bits [B, UE, coded bits]: LDPC output (rate-matched codeword);
        data_bits [B, UE, L, data RE, bits per symbol]: Gray labels of x_data;
        payload_bits [B, UE, Nb]: transport-block bits;
        y [B, 1, RX, T, F]: received grid on the used subcarriers;
        h_true [B, 1, RX, UE, L, T, F]: effective channel (precoding and power scale);
        h_ls [B, 1, RX, UE, L, D, M]: CDM-despread LS estimates per DMRS block;
        ls_variance [B]: mean LS error variance per block;
        noise_var: N0; data_mask [UE, L, T, F] bool: True on data REs;
        dmrs_symbols [D]: DMRS symbol indices in the slot.
    """
    from nr_ul_sim.paper_ce import BlockEstimator
    from nr_ul_sim.pusch import strip_guard_subcarriers

    tx = sim.transmitter
    captured = {}

    def save(name):
        def hook(module, inputs, output):
            captured[name] = output.detach().clone()
        return hook

    # Forward hooks copy the layer-mapped data symbols and the LDPC-coded bits
    # out of the transmitter while generate_slot runs; they are removed even if
    # transmission fails. slot: y [B, 1, RX, T, Nfft], b [B, UE, Nb],
    # h [B, 1, RX, UE, A, T, Nfft], no = N0.
    hooks = [
        tx._layer_mapper.register_forward_hook(save("x_data")),
        tx._tb_encoder.register_forward_hook(save("coded_bits")),
    ]
    try:
        slot = sim.generate_slot(batch_size, snr_db, 0.0)
    finally:
        for hook in hooks:
            hook.remove()

    # LS front end of DenoiseRx: LS at the DMRS REs, h = y·conj(p)/|p|², then
    # OCC/CDM despreading (DMRS type 1), which averages adjacent pilots and
    # separates the ports of one CDM group, leaving one complex value per
    # 4-subcarrier block. blocks: [B, 1, RX, UE, L, D, M], variance: [B].
    front = BlockEstimator(
        tx.resource_grid,
        sim.cfg.resolved_dmrs_length,
        sim.cfg.dmrs_additional_position,
        sim.cfg.num_cdm_groups_without_data,
    )
    blocks, variance = front.blocks(slot["y"], torch.as_tensor(slot["no"], device=sim.device))

    # Recover the Gray bits of each transmitted data symbol by nearest
    # constellation point (TS 38.211 clause 5.1 mapping): bit targets for the BCE.
    from nr_ul_sim.losses import constellation

    points, labels = constellation(sim.cfg.modulation)
    nearest = (captured["x_data"].unsqueeze(-1) - points.to(sim.device)).abs().argmin(-1)
    captured["data_bits"] = labels.to(sim.device)[nearest]

    return dict(
        **captured,
        payload_bits=slot["b"],
        y=strip_guard_subcarriers(slot["y"], sim.cfg.guard_carriers),
        h_true=sim.true_channel(slot["h"]),
        h_ls=blocks,
        ls_variance=variance,
        noise_var=torch.as_tensor(slot["no"], device=sim.device),
        data_mask=tx.pilot_pattern.mask == 0,
        dmrs_symbols=torch.as_tensor(sim.rx.dmrs_syms, device=sim.device),
    )


def generate_dataset(
    config_path,
    channels,
    output,
    snrs=(0.0, 10.0, 20.0),
    batch_size=2,
    device="cpu",
    existing="error",
):
    """Write one ``sample_NNNNNN.npz`` per (channel group, modulation, SNR) from a channel bank.

    Channels are replayed from the bank, never regenerated (create=False), and
    the bank is locked while it is read. For each (channel, modulation) the
    first plan row supplies the scenario. Records follow plan order, then SNR
    order. ``manifest.json`` is rewritten after every record with
    ``complete=False`` and finally with ``complete=True``; only complete
    datasets are accepted by :func:`debug_sample`.

    Returns:
        the dataset directory.
    """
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
    """Return live tensors, network and gradients for IDE variable inspection.

    Runs one differentiable training step without the optimizer update:
    LS blocks -> DenoiseRx -> h_hat -> LMMSE equalisation of the data REs ->
    bit-wise BCE against the transmitted symbols -> backward.

    Args:
        dataset: complete dataset directory (generate_dataset).
        index: record index in the manifest.
        device: "cpu" or "cuda".
        checkpoint: optional trusted DenoiseRx checkpoint; None uses freshly
            initialised weights (the residual output layer starts at zero, so
            h_hat starts as the linear LS interpolation of the blocks).

    Returns:
        dict with sample (loaded tensors), model, inputs [N, 2, D, M],
        h_hat [B, 1, RX, UE, L, T, F], x_hat [B, UE, L, data RE],
        effective_noise [B, UE, L, data RE], loss, gradients (per parameter)
        and metrics (bce, nmse, gradient_norm), also printed as JSON.
    """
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
    h_ls = sample["h_ls"]  # [B, 1, RX, UE, L, D, M]

    # Each (slot, RX antenna, UE, layer) is an independent estimation slice:
    # flatten to [N, D, M], scale each slice to unit RMS (to_input returns the
    # real/imag stack [N, 2, D, M] and the RMS scale [N]) and run the network
    # with the autograd graph kept. prediction: [N, 2, T, F] real/imag.
    inputs, scale = to_input(h_ls.reshape(-1, *h_ls.shape[-2:]))
    prediction = net(inputs)  # Deliberately avoid the inference-only estimate_slices helper.

    # Undo the normalisation and restore the slice axes.
    # h_hat: [B, 1, RX, UE, L, T, F] complex
    h_hat = (torch.complex(prediction[:, 0], prediction[:, 1]) * scale[:, None, None]).reshape(
        *h_ls.shape[:-2], prediction.shape[-2], prediction.shape[-1])

    # LMMSE per RE with the estimated channel used as if it were exact (Sionna,
    # unbiased form): G = Hᴴ(HHᴴ + S)⁻¹, x̂ = diag(GH)⁻¹·G·y, with white noise
    # S = N0·I_RX; no_eff is the residual noise-plus-interference variance per stream.
    # H: [B, T, F, RX, UE·L], y: [B, T, F, RX]; x_grid, no_eff: [B, T, F, UE·L]
    b, _, r, u, l, t, f = h_hat.shape
    h = h_hat[:, 0].permute(0, 4, 5, 1, 2, 3).reshape(b, t, f, r, u * l)
    y = sample["y"][:, 0].permute(0, 2, 3, 1)
    covariance = sample["noise_var"] * torch.eye(r, device=device, dtype=h.dtype)
    x_grid, no_eff = lmmse_equalizer(y, h, covariance.expand(b, t, f, r, r))
    # [B, UE, L, T·F], REs in symbol-major order like the resource grid mapper.
    x_grid = x_grid.permute(0, 3, 1, 2).reshape(b, u, l, t * f)
    no_eff = no_eff.permute(0, 3, 1, 2).reshape(b, u, l, t * f)

    # Keep only data resource elements; pilots are excluded from the BCE. The
    # gathered order matches x_data. x_hat, variance: [B, UE, L, data RE]
    mask = sample["data_mask"].reshape(u, l, t * f)
    indices = torch.stack(
        [torch.stack([torch.where(mask[i, j])[0] for j in range(l)]) for i in range(u)]
    )
    indices = indices.unsqueeze(0).expand(b, -1, -1, -1)
    x_hat = torch.gather(x_grid, -1, indices)
    variance = torch.gather(no_eff, -1, indices).clamp_min(1e-8)

    # Bit-wise BCE: exact (log-sum-exp) bit LLRs of x̂ computed with noise
    # variance no_eff are the logits, the Gray bits of x_data the targets.
    # Backpropagate through LMMSE and DenoiseRx; no optimizer step.
    loss = complex_bce(x_hat, sample["x_data"], modulation=record["modulation"], noise_var=variance)
    loss.backward()
    gradients = {name: p.grad for name, p in net.named_parameters() if p.grad is not None}
    if (
        not torch.isfinite(loss)
        or not gradients
        or not all(torch.isfinite(g).all() for g in gradients.values())
    ):
        raise RuntimeError("Nonfinite loss or missing/nonfinite gradients")

    # nmse = E|ĥ − h|² / E|h|² over the whole record; gradient_norm is the
    # global L2 norm over all parameters, ‖(‖g_1‖, ‖g_2‖, ...)‖.
    metrics = dict(
        bce=float(loss.detach()),
        nmse=float(((h_hat - sample["h_true"]).abs().square().mean()
                    / sample["h_true"].abs().square().mean()).detach()),
        gradient_norm=float(torch.stack([g.norm() for g in gradients.values()]).norm()),
    )
    print(json.dumps(metrics, indent=2))
    return dict(
        sample=sample,
        model=net,
        inputs=inputs,
        h_hat=h_hat,
        x_hat=x_hat,
        effective_noise=variance,
        loss=loss,
        gradients=gradients,
        metrics=metrics,
    )


def channel_statistics(channels, output, existing="error"):
    """Describe each normalized full OFDM grid; correlation is not centered covariance.

    For every channel of a bank (h [1, 1, RX, UE, A, T, Nfft], unit mean power
    per UE) this computes:

    * power statistics of |h|² over all entries: mean, std and quantiles;
    * correlation versus lag along frequency (bins, plotted in kHz) and time
      (OFDM symbols):
      ρ(ℓ) = |E[h_n h*_{n+ℓ}]| / √(E|h_n|² · E|h_{n+ℓ}|²),
      averaged over all other axes and over n = 0 .. N−1−ℓ. The frequency
      curve reflects the delay spread (coherence bandwidth ≈ 1/(5·τ_rms) at
      ρ = 0.5); the time curve reflects the Doppler spread (for isotropic
      scattering ρ(Δt) ≈ |J0(2π f_D Δt)| with f_D = v·f_c/c);
    * eigenvalues of the RX second-moment matrix R = (1/N) Σ_n h_n h_nᴴ over
      every (UE, port, symbol, bin) column h_n ∈ ℂ^RX: spatial correlation and
      effective rank of the array response.

    The CIR-based features stored by wp_study.physics.features (RMS delay
    spread, adjacent-bin and first/last-symbol correlation, condition number)
    are copied into each report.

    Writes ``statistics.json``, ``<channel_id>.png`` and ``README.md``;
    returns the list of per-channel reports.
    """
    import matplotlib.pyplot as plt

    disjoint(output, channels)
    with source_lock(channels), output_directory(output, "statistics", existing) as root:
        reports = []
        for path in sorted(Path(channels).glob("channels/*/channel.npz")):
            meta = json.loads(path.with_suffix(".json").read_text())
            if checksum(path) != meta["sha256"]:
                raise ValueError(f"Channel checksum mismatch: {path.name}")
            with np.load(path, allow_pickle=False) as data:
                h = data["h"]  # [1, 1, RX, UE, A, T, Nfft]

            def correlation(axis):
                # Uncentered normalized correlation magnitude ρ(ℓ) for every lag
                # ℓ = 0 .. len(axis)−1 along one axis; ρ(0) = 1.
                values = []
                for lag in range(h.shape[axis]):
                    a = np.take(h, range(h.shape[axis] - lag), axis=axis)
                    b = np.take(h, range(lag, h.shape[axis]), axis=axis)
                    values.append(
                        float(
                            abs(np.mean(a * b.conj()))
                            / np.sqrt(np.mean(abs(a) ** 2) * np.mean(abs(b) ** 2))
                        )
                    )
                return values

            power = abs(h) ** 2
            fc, tc = correlation(-1), correlation(-2)

            # RX second-moment matrix, not a centered covariance.
            # h_rx: [RX, UE·A·T·Nfft], covariance: [RX, RX] Hermitian, eig ascending.
            h_rx = np.moveaxis(h, 2, 0).reshape(h.shape[2], -1)
            covariance = h_rx @ h_rx.conj().T / h_rx.shape[1]
            eig = np.linalg.eigvalsh(covariance).clip(0)

            report = dict(
                channel_id=meta["channel_id"],
                channel=meta["channel"],
                mean_power=float(power.mean()),
                power_std=float(power.std()),
                power_quantiles=np.quantile(power, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
                frequency_correlation=fc,
                symbol_correlation=tc,
                rx_covariance_eigenvalues=eig.tolist(),
                **meta["features"],
            )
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
        (root / "README.md").write_text(
            "# Channel statistics\n\nFull FFT-grid uncentered correlations and RX second-moment eigenvalues.\n"
            "Power is normalized per UE; it is not absolute path loss.\n"
            "Delay features come from the stored CIR metadata. A single slot does not establish long-term coherence time.\n"
        )
    return reports
