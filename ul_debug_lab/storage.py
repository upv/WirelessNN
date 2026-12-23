"""Numeric replay bundles and strict aligned measured-IQ ingestion.

Disk side of the IQ debugger:

    save_capture / load_capture   ``<slot>/capture/{arrays.npz, manifest.json}``,
                                  schema "ul-debug-iq-v1", SHA-256 checked
    load_measured                 one synchronized measured slot from a
                                  "ul-debug-measured-v1" manifest -> Capture
    save_trace                    every tensor of a SlotTrace -> trace.npz + shapes.json
    runtime_metadata, write_report, write_json, sha256

Measured IQ enters the uplink chain at the same point as synthetic IQ (before
CP removal), so the same receiver stages and counts apply to both.
"""

from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nr_ul_sim.iq_recording import load_iq, ofdm_demodulate
from nr_ul_sim.parameters import SimConfig
from nr_ul_sim.receivers import pilot_grid
from .waveform import Capture


def write_json(path, value):
    """Write indented JSON; NaN/inf are rejected so missing values stay null."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_capture(root, capture, cfg):
    """Use a new private directory; never acquire or remove another run's lock.

    Tensor fields of ``Capture`` go to arrays.npz (by field name), all other
    fields and the full ``SimConfig`` to manifest.json with the NPZ checksum.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    arrays = {
        f.name: getattr(capture, f.name).detach().cpu().numpy()
        for f in fields(Capture)
        if torch.is_tensor(getattr(capture, f.name))
    }
    np.savez_compressed(root / "arrays.npz", **arrays)
    metadata = {
        f.name: getattr(capture, f.name)
        for f in fields(Capture)
        if f.name not in arrays
    }
    write_json(
        root / "manifest.json",
        dict(
            schema="ul-debug-iq-v1",
            config=asdict(cfg),
            capture=metadata,
            arrays=sorted(arrays),
            sha256=sha256(root / "arrays.npz"),
        ),
    )


def load_capture(root, device):
    """Load a saved capture after schema, checksum and array-list checks.

    Returns:
        (Capture with tensors on ``device``, saved SimConfig dict).
    """
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text())
    if (
        meta["schema"] != "ul-debug-iq-v1"
        or sha256(root / "arrays.npz") != meta["sha256"]
    ):
        raise ValueError("Replay schema or checksum mismatch")
    with np.load(root / "arrays.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(meta["arrays"]):
            raise ValueError("Replay array list mismatch")
        arrays = {
            key: torch.as_tensor(archive[key], device=device) for key in archive.files
        }
    capture = Capture(**meta["capture"], **arrays)
    if not torch.isfinite(capture.iq).all() or not capture.iq.is_complex():
        raise ValueError("Replay IQ must be finite and complex")
    return capture, meta["config"]


def load_measured(path, tx, device):
    """Load one explicit synchronized slot; reject unknown or mismatched grants.

    This is not a blind synchronizer. The manifest must include FFT/CP/rate,
    actual pilots and reserved mask, noise variance, selection provenance, and
    a SimConfig describing exactly the supported full-slot PUSCH allocation.
    No truth/TB reference is inferred from successfully decoded data.

    The slot is cut at ``start_sample`` (first CP sample) and de-rotated by
    the declared CFO, s[n] · exp(-j2π · cfo · n / fs) with the absolute sample
    index n, the same convention as ``ofdm_demodulate``.

    Returns:
        Capture with iq [1, RX, Ns] complex64, no truth or payload.
    """
    path = Path(path).resolve()
    meta = json.loads(path.read_text())
    if meta.get("schema") != "ul-debug-measured-v1":
        raise ValueError("Unsupported measured-IQ schema")
    cfg = SimConfig(**meta["config"])
    if type(meta.get("unselected_attempts")) is not bool:
        raise ValueError("Declare whether attempts were selected by decoder outcome")
    if not np.isfinite(meta["noise_var"]) or meta["noise_var"] <= 0:
        raise ValueError("Measured replay needs a positive calibrated noise variance")
    if meta["sample_rate_hz"] != cfg.fft_size * cfg.subcarrier_spacing_khz * 1000:
        raise ValueError("Sample rate does not match FFT and numerology")
    iq = load_iq(
        path.parent / meta["iq_file"],
        format=meta["format"],
        channels=cfg.num_rx_ant,
        scale=meta.get("scale", 1.0),
    )  # [RX, sample]
    start, cp = meta["start_sample"], meta["cp_lengths"]
    # Reuse the established validation for bounds, CP and explicit CFO.
    # The demodulated grid itself is discarded.
    ofdm_demodulate(
        iq,
        fft_size=cfg.fft_size,
        cp_lengths=cp,
        sample_rate_hz=meta["sample_rate_hz"],
        start_sample=start,
        cfo_hz=meta.get("cfo_hz", 0.0),
    )
    if len(cp) != cfg.num_ofdm_symbols:
        raise ValueError("CP list does not cover the configured allocation")
    # Cut exactly one slot (Ns samples) and remove the CFO: iq [RX, Ns].
    size = sum(cp) + cfg.fft_size * len(cp)
    n = np.arange(start, start + size)
    phase = np.exp(-2j * np.pi * meta.get("cfo_hz", 0.0) * n / meta["sample_rate_hz"])
    iq = (iq[:, start : start + size] * phase).astype(np.complex64)
    # The recorded grant must equal what the configured transmitter would send:
    # reserved/data mask, DMRS values per port and the allocated FFT bins.
    with np.load(path.parent / meta["grant_file"], allow_pickle=False) as grant:
        pilots = pilot_grid(tx.pilot_pattern).cpu().numpy()
        if not np.array_equal(
            grant["reserved_mask"], tx.pilot_pattern.mask.cpu().numpy()
        ):
            raise ValueError(
                "Measured reserved/data mask does not match PUSCH configuration"
            )
        if not np.allclose(grant["pilot_grid"], pilots, rtol=0, atol=1e-6):
            raise ValueError("Measured DMRS sequence/ports do not match configuration")
        bins = np.asarray(tx.resource_grid.effective_subcarrier_ind)
        if not np.array_equal(grant["fft_bins"], bins):
            raise ValueError(
                "Measured grant bins do not match the supported allocation"
            )
    return Capture(
        torch.as_tensor(iq[None], device=device),
        cp,
        meta["sample_rate_hz"],
        meta["noise_var"],
        meta.get("snr_db"),
        source_kind="measured_time_iq",
        unselected=meta["unselected_attempts"],
    )


def save_trace(root, trace):
    """Full named numerical intermediates, plus shapes/axes described in README.

    SlotTrace tensors keep their field name; ReceiverTrace tensors are stored
    as "<estimator>__<receiver>/<field>".
    """
    arrays = {
        f.name: getattr(trace, f.name).detach().cpu().numpy()
        for f in fields(trace)
        if torch.is_tensor(getattr(trace, f.name))
    }
    for key, result in trace.comparisons.items():
        for f in fields(result):
            value = getattr(result, f.name)
            if torch.is_tensor(value):
                arrays[f"{key}/{f.name}"] = value.detach().cpu().numpy()
    np.savez_compressed(Path(root) / "trace.npz", **arrays)
    write_json(
        Path(root) / "shapes.json",
        {
            key: dict(shape=list(value.shape), dtype=str(value.dtype))
            for key, value in arrays.items()
        },
    )


def runtime_metadata(device, checkpoints):
    """Record software and local source identity without machine or user details.

    ``debug_source_sha256`` hashes the names and bytes of every ul_debug_lab/*.py,
    so any source edit (comments included) changes it.
    """
    from importlib.metadata import version
    import subprocess

    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    try:
        base = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=package,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        base = None
    return dict(
        device=device,
        torch=version("torch"),
        sionna=version("sionna"),
        numpy=version("numpy"),
        base_commit=base,
        debug_source_sha256=digest.hexdigest(),
        checkpoint_sha256={name: sha256(path) for name, path in checkpoints.items()},
    )


def write_report(root, rows):
    """Human-readable counts complement the machine-readable report and figures.

    ``rows`` are the pooled rows of ``run_debug.aggregate``.
    """
    lines = [
        "# UL processing debug report",
        "",
        "Offline debug samples, not a statistical BLER benchmark.",
        "",
        "Receiver weights are calculated per RE after channel interpolation; no weight interpolation is applied.",
        "",
        "| Comparison | SNR dB | TB errors / attempts | BLER | CRC failures / attempts | NMSE dB |",
        "| --- | ---: | --- | ---: | --- | ---: |",
    ]
    for row in rows:

        def number(value):
            return "unavailable" if value is None else f"{value:.6g}"

        lines.append(
            f"| {row['comparison']} | {number(row['snr_db'])} | "
            f"{row['tb_errors']} / {row['tb_attempts']} | {number(row['bler'])} | "
            f"{row['crc_failures']} / {row['crc_attempts']} | {number(row['nmse_db'])} |"
        )
    lines += [
        "",
        "See index.html for all figures, attempts.json for per-batch counts,",
        "and slot_*/trace.npz for complete intermediates. Missing references are unavailable, never zero.",
        "",
    ]
    (Path(root) / "REPORT.md").write_text("\n".join(lines))
