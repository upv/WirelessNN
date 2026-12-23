"""The link-level simulator: one PUSCH slot end to end, and SNR sweeps over it.

Per Monte-Carlo iteration (:meth:`NRUplinkSimulator.measure_point`)::

    transmit            bits -> LDPC -> QAM -> layers -> resource grid with DMRS
    generate_slot       serving channel, interferers, thermal noise  -> slot dict
    estimate_csi        every configured channel estimator on the same slot
    detect              equalise (MR / ZF / L-MMSE / IRC), demap, LDPC-decode

:meth:`NRUplinkSimulator.run` repeats this over the SNR and IoT lists of the
:class:`~nr_ul_sim.parameters.SimConfig` and interpolates the working points.
All receivers and estimators see the same slots, so their curves differ only
by the receiver, not by the random realisation.

Tensor layouts (Sionna conventions; ``B`` = batch of slots):

    x      [B, UE, UE ant, symbol, FFT bin]             transmitted grid
    h      [B, 1, RX ant, UE, UE ant, symbol, FFT bin]  frequency-domain channel
    y      [B, 1, RX ant, symbol, FFT bin]              received grid
    h_hat  [B, 1, RX ant, UE, stream, symbol, used subcarrier]
    b      [B, UE, transport-block bits]

i.e. ``x [B, UE, A, T, Nfft]``, ``h [B, 1, RX, UE, A, T, Nfft]``,
``y [B, 1, RX, T, Nfft]``, ``h_hat [B, 1, RX, UE, L, T, F]``, ``b [B, UE, Nb]``.

Slot dict (:meth:`NRUplinkSimulator.generate_slot`, extended by
:meth:`~NRUplinkSimulator.estimate_csi` and :meth:`~NRUplinkSimulator.detect`):

    b, y, h, h_int, no, iot_db     transmitted bits, received grid, true serving /
                                   interferer channels, N0, IoT [dB]
    csi                            {estimator: (h_hat, err_var)}
    h_hat, err_var                 CSI of the first non-perfect estimator
    h_perf                         true effective channel [B, 1, RX, UE, L, T, F]
    real_cov_csi, real_covariance  irc_real's own CSI and R_iot (cached per slot)

Result of :meth:`NRUplinkSimulator.run`::

    {"config": SimConfig.summary(), "device": "cpu" | "cuda...",
     "duration_s": float,
     "iot": {str(iot_db): {curve key: {"snr_db", "ber", "bler", "stats",
                                       "working_point_db", "working_point_bler_db"}}}}

Curve keys come from :func:`~nr_ul_sim.parameters.detection_keys`; ``stats``
holds :meth:`~nr_ul_sim.metrics.ErrorStats.as_dict` per SNR point.

RNG: Sionna, torch and numpy are seeded once in the constructor; afterwards
the draws follow the call order of :meth:`~NRUplinkSimulator.generate_slot`
(topology, bits, serving channel, interferer channel and symbols, noise), so a
run is reproducible for a given configuration and device.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from .channels import build_cdl_links, build_system_level_channel, set_system_topology
from .interference import (
    irc_interference_covariance,
    random_ofdm_grid,
    serving_plus_interference,
)
from .metrics import ErrorStats, SweepResult, working_point_snr
from .parameters import (
    SimConfig,
    detection_keys,
    receiver_uses_perfect_csi,
    snrdb_to_noise_var,
)
from .pusch import build_transmitter
from .receivers import build_receivers, effective_channel


def _cuda_error() -> str | None:
    """Why CUDA cannot be used (``None`` when a tensor can be allocated on it)."""
    try:
        if not torch.cuda.is_available():
            return "torch.cuda.is_available() is False"
        torch.zeros(1, device="cuda")
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _select_device(requested: str = "auto") -> torch.device:
    """The device for ``SimConfig.device``.

    ``auto``: CUDA when it actually works (a tensor can be allocated), else the
    CPU. ``cpu``: always the CPU. ``cuda``: CUDA, or ``RuntimeError`` rather
    than a silent fallback.
    """
    if requested == "cpu":
        return torch.device("cpu")
    error = _cuda_error()
    if requested == "cuda" and error is not None:
        raise RuntimeError(f"device='cuda' requested but CUDA is unusable ({error})")
    return torch.device("cuda" if error is None else "cpu")


class NRUplinkSimulator:
    """5G NR PUSCH uplink for one :class:`SimConfig`.

    ``run()`` returns the whole campaign; ``generate_slot`` / ``estimate_csi`` /
    ``detect`` expose the stages for step-by-step use (see
    ``examples/02_one_slot_step_by_step.py``). Subclasses replace the channel
    by overriding ``_make_model`` and ``_draw_topology``.
    """

    def __init__(self, cfg: SimConfig):
        import sionna.phy
        from sionna.phy.channel import ApplyOFDMChannel, GenerateOFDMChannel

        # Device and seeds first: everything below may draw random numbers or
        # allocate tensors on Sionna's configured device.
        self.device = _select_device(cfg.device)
        sionna.phy.config.device = "cuda:0" if self.device.type == "cuda" else "cpu"
        sionna.phy.config.seed = cfg.seed
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.cfg = cfg
        self.transmitter = build_transmitter(cfg)
        self.rx = build_receivers(self.transmitter, cfg)
        self.apply_channel = ApplyOFDMChannel()

        # Serving and interferer channels on the padded FFT grid, each link
        # normalised to unit average energy per RE.
        rg = self.transmitter.resource_grid
        self.serving_model = self._make_model(cfg.num_ue)
        self.gen_serving = GenerateOFDMChannel(self.serving_model, rg, normalize_channel=True)
        self.int_model = None
        self.gen_int = None
        if cfg.num_interferers > 0:
            self.int_model = self._make_model(cfg.num_interferers)
            self.gen_int = GenerateOFDMChannel(self.int_model, rg, normalize_channel=True)

    def _make_model(self, num_tx: int):
        """Sionna channel model with ``num_tx`` transmitters (serving UEs or interferers)."""
        if self.cfg.channel in ("umi", "uma"):
            return build_system_level_channel(self.cfg)
        return build_cdl_links(self.cfg, num_tx)

    def transmit(self, batch_size: int):
        """PUSCH grid of every UE with the configured per-UE power normalisation.

        Returns ``x [B, UE, A, T, Nfft]`` (data and DMRS, × ``layer_power_scale``)
        and the transport blocks ``b [B, UE, Nb]``.
        """
        x, b = self.transmitter(batch_size)
        scale = self.cfg.layer_power_scale
        if scale != 1.0:
            x = x * scale
        return x, b

    def interferer_grid(self, batch_size: int, like: torch.Tensor) -> torch.Tensor:
        """Unit-power Gaussian symbols of the interferers on the used subcarriers.

        ``[B, I, A, T, Nfft]`` with the real dtype and device of ``like``.
        """
        cfg = self.cfg
        return random_ofdm_grid(
            batch_size, cfg.num_interferers, cfg.resolved_ue_ant,
            cfg.num_ofdm_symbols, cfg.fft_size,
            dtype=like.real.dtype, device=like.device,
            guard_carriers=cfg.guard_carriers,
        )

    def _draw_topology(self, batch_size: int, iot_db: float) -> None:
        """New UMi/UMa drop for this batch (CDL has no topology)."""
        cfg = self.cfg
        if cfg.channel in ("umi", "uma"):
            set_system_topology(self.serving_model, cfg, batch_size, cfg.num_ue)
            if iot_db > 0.0 and self.int_model is not None:
                set_system_topology(self.int_model, cfg, batch_size, cfg.num_interferers)

    def generate_slot(self, batch_size: int, snr_db: float, iot_db: float):
        """Transmit one batch of slots through channel, interference and noise.

        Returns the slot dict used by the receiver stages: ``b`` transmitted
        bits, ``y`` received grid, ``h`` / ``h_int`` true serving / interferer
        channels (``h_int`` is ``None`` without interference), ``no`` noise
        variance and ``iot_db``.
        """
        cfg = self.cfg
        self._draw_topology(batch_size, iot_db)

        # PUSCH grid x [B, UE, A, T, Nfft] and its transport blocks b [B, UE, Nb];
        # N0 = 10^(-SNR_dB/10) per RX antenna and RE (unit channel energy).
        x, b = self.transmit(batch_size)
        no = snrdb_to_noise_var(snr_db)

        # Serving signal through its channel, per RX antenna and RE
        # y_s = Σ_{UE, A} h · x (no noise yet).
        # h_s [B, 1, RX, UE, A, T, Nfft], y_s [B, 1, RX, T, Nfft]
        h_s = self.gen_serving(batch_size)
        y_s = self.apply_channel(x, h_s)

        # Interferers only when IoT > 0: Gaussian symbols through their own
        # channels, h_i [B, 1, RX, I, A, T, Nfft], y_i [B, 1, RX, T, Nfft];
        # they are scaled to the IoT together with the noise draw below.
        h_i = y_i = None
        if iot_db > 0.0 and self.gen_int is not None:
            h_i = self.gen_int(batch_size)
            y_i = self.apply_channel(self.interferer_grid(batch_size, x), h_i)

        return {
            "b": b,
            "y": serving_plus_interference(
                y_s, y_i, no, iot_db, cfg.num_interferer_streams
            ),
            "h": h_s,
            "h_int": h_i,
            "no": no,
            "iot_db": iot_db,
        }

    def _keys(self) -> list[tuple[str, str, str]]:
        """``(result key, receiver, estimator)`` of every curve, see ``detection_keys``."""
        return detection_keys(self.cfg.receivers, self.cfg.channel_estimators)

    def true_channel(self, h):
        """True channel as the receiver sees it: used subcarriers, precoding and power scale.

        ``[B, 1, RX, UE, A, T, Nfft] -> [B, 1, RX, UE, L, T, F]``, see
        :func:`~nr_ul_sim.receivers.effective_channel`.
        """
        return effective_channel(h, self.cfg.guard_carriers, self.rx.w, self.cfg.layer_power_scale)

    def estimate_csi(self, slot: dict[str, Any]) -> None:
        """Run every configured estimator: ``slot["csi"][name] = (h_hat, err_var)``.

        Also stores the true channel as ``slot["h_perf"]`` when something needs
        it, and the first non-perfect estimate as ``slot["h_hat"]`` / ``slot["err_var"]``.
        ``h_hat`` is ``[B, 1, RX, UE, L, T, F]``; ``err_var`` is broadcastable
        to it (a zero scalar for ``perfect``). ``slot["no"]`` becomes a tensor.
        """
        y, no = slot["y"], slot["no"]
        if not torch.is_tensor(no):
            no = torch.tensor(no, device=y.device, dtype=y.real.dtype)
            slot["no"] = no

        need_perf = "perfect" in self.cfg.channel_estimators or any(
            receiver_uses_perfect_csi(n, self.cfg.perfect_csi) for n in self.cfg.receivers
        )
        if need_perf:
            slot["h_perf"] = self.true_channel(slot["h"])

        slot["csi"] = {}
        default = None
        for name in self.cfg.channel_estimators:
            if name == "perfect":
                h_hat = slot["h_perf"]
                err_var = torch.zeros((), dtype=h_hat.real.dtype, device=h_hat.device)
            else:
                h_hat, err_var = self.rx.estimate(y, no, name)
            slot["csi"][name] = (h_hat, err_var)
            if default is None and name != "perfect":
                default = name

        if default is None:
            default = self.cfg.channel_estimators[0]
        slot["h_hat"], slot["err_var"] = slot["csi"][default]

    def detect(self, slot: dict[str, Any], receiver_name: str, estimator: str | None = None):
        """Decoded bits of one receiver with one estimator's CSI on this slot.

        ``ideal_mmse``, ``perfect`` and ``cfg.perfect_csi`` use the true channel.
        IRC gets the interference covariance chosen by ``cfg.iot_cov``.
        Returns ``b_hat [B, UE, Nb]``.
        """
        if "csi" not in slot and "h_hat" not in slot:
            self.estimate_csi(slot)
        y, no = slot["y"], slot["no"]

        # CSI for the detector, h_hat [B, 1, RX, UE, L, T, F]: the true
        # effective channel with zero error (genie), else the estimator's.
        if estimator is None:
            estimator = self.cfg.channel_estimators[0]
        use_true = estimator == "perfect" or receiver_uses_perfect_csi(
            receiver_name, self.cfg.perfect_csi
        )
        if use_true:
            if "h_perf" not in slot:
                slot["h_perf"] = self.true_channel(slot["h"])
            h_hat = slot["h_perf"]
            err_var = torch.zeros((), dtype=h_hat.real.dtype, device=h_hat.device)
        elif "csi" in slot:
            h_hat, err_var = slot["csi"][estimator]
        else:
            h_hat, err_var = slot["h_hat"], slot["err_var"]

        # Interference covariance R_iot for the shared IRC equalizer, which uses
        # S = N0 I + diag(err_var) + R_iot. Every receiver resets it, so the
        # value never leaks from one detection to the next.
        if receiver_name == "irc_real":
            # Cache received-signal-only CSI independently of the detector's
            # estimator, including when the detector is genie-aided.
            if "real_cov_csi" not in slot:
                if "ls_soft_window" in slot.get("csi", {}):
                    slot["real_cov_csi"] = slot["csi"]["ls_soft_window"][0]
                else:
                    slot["real_cov_csi"] = self.rx.real_cov_estimator(y, no)[0]
            if "real_covariance" not in slot:
                # Per-band DMRS residual covariance [B, F, RX, RX], minus N0 I;
                # the equalizer adds N0 I back.
                slot["real_covariance"] = irc_interference_covariance(
                    None,
                    y,
                    no,
                    0.0,
                    method="incm_oas",
                    h_hat=slot["real_cov_csi"],
                    pilot_grid=self.rx.pilot_grid,
                    dmrs_syms=self.rx.dmrs_syms,
                    guard_carriers=self.cfg.guard_carriers,
                    band_sc=self.cfg.incm_band_sc,
                )
            self.rx.irc_eq.set_covariance(slot["real_covariance"])
        elif receiver_name == "irc":
            self.rx.irc_eq.set_covariance(
                irc_interference_covariance(
                    slot["h_int"],
                    y,
                    no,
                    slot["iot_db"],
                    method=self.cfg.iot_cov,
                    h_hat=h_hat,
                    pilot_grid=self.rx.pilot_grid,
                    dmrs_syms=self.rx.dmrs_syms,
                    guard_carriers=self.cfg.guard_carriers,
                    band_sc=self.cfg.incm_band_sc,
                )
            )
        else:
            self.rx.irc_eq.set_covariance(0.0)

        return self.rx.decode(y, h_hat, err_var, no, receiver_name)

    def _enough_errors(self, stats: dict[str, ErrorStats]) -> bool:
        """Stopping rule: every curve has both the bit- and the block-error target."""
        cfg = self.cfg
        return all(
            s.bit_errors >= cfg.num_target_bit_errors
            and s.block_errors >= cfg.num_target_block_errors
            for s in stats.values()
        )

    def measure_point(self, snr_db: float, iot_db: float) -> dict[str, ErrorStats]:
        """Monte-Carlo BER/BLER of every (receiver, estimator) at one (SNR, IoT) point.

        Up to ``max_mc_iter`` batches of ``batch_size`` slots; stops early once
        :meth:`_enough_errors`. Returns ``{curve key: ErrorStats}``.
        """
        cfg = self.cfg
        keys = self._keys()
        stats = {key: ErrorStats() for key, _, _ in keys}
        for _ in range(cfg.max_mc_iter):
            slot = self.generate_slot(cfg.batch_size, snr_db, iot_db)
            self.estimate_csi(slot)
            b_np = slot["b"].detach().cpu().numpy()
            for key, receiver, estimator in keys:
                stats[key].update(
                    b_np, self.detect(slot, receiver, estimator).detach().cpu().numpy()
                )
            if self._enough_errors(stats):
                break
        return stats

    def run(self, snr_db=None, iot_db=None, verbose: bool = True) -> dict[str, Any]:
        """SNR sweep for every IoT value.

        Returns ``{"config", "device", "duration_s", "iot": {str(iot): {key: curve}}}``
        where a curve has ``snr_db``, ``ber``, ``bler``, ``stats``,
        ``working_point_db`` and ``working_point_bler_db`` (``None`` = not reached).
        ``snr_db`` / ``iot_db`` override the lists of the configuration.
        """
        cfg = self.cfg
        snr_db = list(cfg.snr_db if snr_db is None else snr_db)
        iot_db = list(cfg.iot_db if iot_db is None else iot_db)
        campaign = {"config": cfg.summary(), "device": str(self.device), "iot": {}}
        t0 = time.time()
        for iot in iot_db:
            campaign["iot"][str(iot)] = self._sweep_snr(snr_db, iot, verbose)
        campaign["duration_s"] = time.time() - t0
        return campaign

    def _sweep_snr(self, snr_db: list[float], iot_db: float, verbose: bool):
        """All curves over ``snr_db`` at one IoT, with working points: ``{key: curve dict}``."""
        cfg = self.cfg
        names = [key for key, _, _ in self._keys()]
        results = {name: SweepResult(snr_db=list(snr_db)) for name in names}
        if verbose:
            csi = "perfect" if cfg.perfect_csi else ",".join(cfg.channel_estimators)
            if not cfg.perfect_csi and "ideal_mmse" in cfg.receivers:
                csi += "; Ideal MMSE uses true H"
            print(
                f"\n=== {cfg.channel.upper()} | {cfg.modulation.upper()} | "
                f"{cfg.num_ue} UE x rank {cfg.num_layers} | "
                f"IoT={iot_db} dB | CSI={csi} ==="
            )

        for snr in snr_db:
            t_snr = time.time()
            stats = self.measure_point(snr, iot_db)
            if verbose:
                parts = [f"SNR {snr:6.1f} dB"]
                parts += [f"{n} BER={s.ber:.3e} BLER={s.bler:.2e}" for n, s in stats.items()]
                parts.append(f"[{time.time() - t_snr:.1f} s]")
                print("  " + " | ".join(parts))
            for name, st in stats.items():
                results[name].ber.append(st.ber)
                results[name].bler.append(st.bler)
                results[name].stats.append(st.as_dict())

        # Working points: SNR where BER / BLER cross their targets (log interpolation).
        out = {}
        for name, res in results.items():
            res.working_point_db = working_point_snr(res.snr_db, res.ber, cfg.target_ber)
            res.working_point_bler_db = working_point_snr(res.snr_db, res.bler, cfg.target_bler)
            out[name] = res.as_dict()
            if verbose:
                wp, wpb = res.working_point_db, res.working_point_bler_db
                txt = f"{wp:.2f} dB" if wp is not None else "not reached"
                txtb = f"{wpb:.2f} dB" if wpb is not None else "not reached"
                print(
                    f"  {name:16s} working point BER={cfg.target_ber:g}: {txt:12s} "
                    f"BLER={cfg.target_bler:g}: {txtb}"
                )
        return out
