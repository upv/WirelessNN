"""Decode identical held-out slots with perfect CSI, linear LS and a saved model.

Metrics stage of the MIMO64 laboratory. For every test-split shard the same
saved y, N0 and reference TBs go through the full Sionna receiver
(LMMSE LinearDetector, max-log LLRs, layer demapping, LDPC + CRC) with three
channels: the true effective channel, the Sionna LS + linear interpolation
estimate, and the trained model. Counts are pooled per
(channel family, modulation, SNR, estimator, UE):

    BLER = Σ failed TBs / Σ TBs, with a Wilson 95 % interval
    NMSE = Σ |h_hat - h_true|² / Σ |h_true|²

and written to RUN/evaluation/<id>/{bler,nmse}.{json,csv}, REPORT.md and plots.
"""

import uuid

import numpy as np
import torch

from mimo64_lab import settings as S
from mimo64_lab.configuration import initialize
from mimo64_lab.dataset import load_sample, manifest
from mimo64_lab.model import build_model
from mimo64_lab.receiver import channel_error_energy, estimate
from mimo64_lab.reporting import write_report
from wp_study.core import checksum, read_json, wilson, write_json
from wp_study.locking import lock
from wp_study.physics import channel, environment


def accumulate_shard(net, sample, simulator, record, counts, energies):
    """Decode all three estimates and add per-UE totals for one saved shard.

    No new noise or payload is generated. The input grid, decoder and reference
    bits are shared; model CSI uncertainty remains zero, as in the original lab.

    Args:
        counts:   {(family, modulation, snr_db, estimator, ue): [errors, blocks]},
                  updated in place.
        energies: same keys, [error energy, reference energy], updated in place.
    """
    # The shard stores y on the used subcarriers only; zero guard bins are put
    # back because the Sionna receiver expects the full FFT grid.
    # received_grid: [B, 1, RX, T, Nfft]
    left_guard, right_guard = simulator.cfg.guard_carriers
    received_grid = torch.nn.functional.pad(sample["y"], (left_guard, right_guard))
    # ls_channel, ls_variance: [B, 1, RX, UE, L, T, F]; the LS error variance
    # enters the detector covariance, perfect CSI and the model use 0.
    ls_channel, ls_variance = simulator.rx.estimate(
        received_grid,
        sample["noise_var"],
        "ls_lin",
    )
    estimators = (
        ("perfect", sample["h_true"], 0.0),
        ("ls_lin", ls_channel, ls_variance),
        ("model", estimate(net, sample), 0.0),
    )

    for name, estimated_channel, csi_variance in estimators:
        # Sionna LMMSE with S = N0 I + diag(Σ err_var), max-log LLRs, layer
        # demapping and LDPC decoding: decoded_bits [B, UE, Nb].
        decoded_bits = simulator.rx.decode(
            received_grid,
            estimated_channel,
            csi_variance,
            sample["noise_var"],
            "lmmse",
        )
        # One transport block per UE and slot; any wrong payload bit fails it.
        # failed_blocks: [B, UE]; error_energy, reference_energy: [UE].
        failed_blocks = (decoded_bits != sample["payload_bits"]).any(dim=-1)
        error_energy, reference_energy = channel_error_energy(
            estimated_channel,
            sample["h_true"],
            failed_blocks.shape[0],
        )
        for ue in range(failed_blocks.shape[1]):
            key = (
                record["row"]["channel"],
                record["row"]["modulation"],
                record["snr_db"],
                name,
                ue,
            )
            block_counts = counts.setdefault(key, [0, 0])
            block_counts[0] += int(failed_blocks[:, ue].sum())
            block_counts[1] += failed_blocks.shape[0]
            channel_energies = energies.setdefault(key, [0.0, 0.0])
            channel_energies[0] += float(error_energy[ue])
            channel_energies[1] += float(reference_energy[ue])


def metric_rows(counts, energies):
    """Convert totals to existing JSON/CSV rows without changing denominators.

    Returns:
        (bler_rows, nmse_rows); BLER = errors / blocks with its Wilson 95 %
        interval, NMSE = error energy / reference energy and its dB value.
    """
    bler_rows = []
    for key, (errors, blocks) in counts.items():
        family, modulation, snr_db, estimator, ue = key
        bler_rows.append(
            dict(
                channel=family,
                modulation=modulation,
                snr_db=snr_db,
                estimator=estimator,
                ue=ue,
                errors=errors,
                blocks=blocks,
                bler=errors / blocks,
                interval95=wilson(errors, blocks),
            )
        )

    nmse_rows = []
    for key, (error, reference) in energies.items():
        if reference <= 0:
            raise ValueError("NMSE requires positive reference channel energy")
        family, modulation, snr_db, estimator, ue = key
        linear_nmse = error / reference
        # JSON cannot represent -inf. Keep exact zero in linear units and null dB.
        nmse_db = 10 * float(np.log10(linear_nmse)) if linear_nmse > 0 else None
        nmse_rows.append(
            dict(
                channel=family,
                modulation=modulation,
                snr_db=snr_db,
                estimator=estimator,
                ue=ue,
                nmse=linear_nmse,
                nmse_db=nmse_db,
                error_energy=error,
                reference_energy=reference,
            )
        )
    return bler_rows, nmse_rows


@torch.no_grad()
def evaluate():
    """Evaluate the latest best checkpoint and present plots after unlocking.

    Uses at most settings.EVAL_MAX_SHARDS test shards (all if None).

    Returns:
        The new RUN/evaluation/<id> directory.
    """
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        data = manifest(root)
        training = root / read_json(root / "latest_training.json")["directory"]
        checkpoint_path = training / "best.pt"
        saved = torch.load(checkpoint_path, map_location=S.DEVICE, weights_only=True)
        if saved["spec"] != data["spec"]:
            raise ValueError("Checkpoint dataset specification mismatch")
        net = build_model(saved["width"], saved["dmrs"]).to(S.DEVICE).eval()
        net.load_state_dict(saved["state_dict"])

        test_records = [row for row in data["records"] if row["split"] == "test"]
        records = test_records
        if S.EVAL_MAX_SHARDS is not None:
            if S.EVAL_MAX_SHARDS < 1:
                raise ValueError("EVAL_MAX_SHARDS must be positive or None")
            records = records[: S.EVAL_MAX_SHARDS]
        if not records:
            raise ValueError("Evaluation requires a nonempty held-out test split")

        counts, energies = {}, {}
        for record in records:
            sample = load_sample(root, record)
            simulator, _ = channel(
                data["spec"]["config"], record["row"], root, create=False
            )
            accumulate_shard(net, sample, simulator, record, counts, energies)
            print(f"Decoded held-out shard {record['file']}", flush=True)

        bler_rows, nmse_rows = metric_rows(counts, energies)
        output = root / "evaluation" / uuid.uuid4().hex[:12]
        output.mkdir(parents=True)
        checkpoint_hash = checksum(checkpoint_path)
        write_json(
            output / "bler.json",
            dict(
                metrics=bler_rows,
                evaluated_shards=len(records),
                available_test_shards=len(test_records),
                checkpoint_sha256=checkpoint_hash,
                environment=environment(),
            ),
        )
        write_json(
            output / "nmse.json",
            dict(
                metrics=nmse_rows,
                evaluated_shards=len(records),
                checkpoint_sha256=checkpoint_hash,
                definition="Sum squared channel error / sum reference energy, per UE, across all occupied REs",
                zero_nmse_db="null represents negative infinity",
                plot_floor_db=-120.0,
            ),
        )
        write_report(output, bler_rows, nmse_rows, len(records))

    # A user can leave windows open indefinitely without retaining writer ownership.
    from mimo64_lab.plots import show_results

    show_results(output, show=S.SHOW_PLOTS)
    return output
