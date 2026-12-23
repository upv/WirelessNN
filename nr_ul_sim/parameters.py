"""Simulation configuration: the names the simulator understands and ``SimConfig``.

Everything a run depends on is a field of :class:`SimConfig`; the command line
(:mod:`nr_ul_sim.cli`) maps onto it one to one. The tuples at the top are the
single source of truth for the allowed channels, modulations, receivers and
channel estimators — the CLI choices, the validation below and ``--list`` all
read them.

Every stage of the chain (TX -> channel -> noise/interference -> CE ->
detection -> demapping -> LDPC -> metrics) reads its settings from
``SimConfig``; derived quantities (guard bins, MCS, DMRS length, power scale,
N0 via :func:`snrdb_to_noise_var`) are properties here so that all modules
agree on them. Also here: name canonicalisation (aliases), the estimator
plugin registry (:func:`register_estimator`, :func:`load_estimator_plugin`)
and :func:`detection_keys`, which names the result curves.

Conventions: the channel has unit average energy per RE, SNR is per RX
antenna and RE for one UE, ``N0 = 10^(-SNR_dB/10)``; IoT is the total
other-cell interference power per RX antenna over N0 (an INR), ``0`` means no
interference; each UE layer is scaled by ``1/√L`` by default (unit total UE
power before codebook precoding).
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


RECEIVERS = ("mr", "lmmse", "ideal_mmse", "zf", "irc", "irc_real")
RECEIVER_ALIASES = {
    "mmse_ideal": "ideal_mmse",
    "lmmse_ideal": "ideal_mmse",
    "idealmmse": "ideal_mmse",
    "perfect_mmse": "ideal_mmse",
    "mmse_perfect": "ideal_mmse",
}
RECEIVER_INFO = {
    "mr": "matched filter (maximum ratio); ignores all interference",
    "lmmse": "MMSE with S = N0 I; other-cell interference treated as white noise",
    "ideal_mmse": "the lmmse combiner with the true channel (genie bound)",
    "zf": "zero forcing among the co-scheduled layers",
    "irc": "MMSE with S = R_iot + N0 I; rejects coloured other-cell interference",
    "irc_real": "IRC with per-band OAS DMRS residual covariance from soft-window CSI (no true channels)",
}
CHANNELS = ("cdl-b", "cdl-c", "cdl-d", "umi", "uma")
CHANNEL_INFO = {
    "cdl-b": "3GPP CDL-B, NLoS clusters, default RMS delay spread 100 ns",
    "cdl-c": "3GPP CDL-C, NLoS clusters, default RMS delay spread 300 ns",
    "cdl-d": "3GPP CDL-D, LoS + clusters, default RMS delay spread 100 ns",
    "umi": "3GPP 38.901 urban micro drop; delay spread drawn per drop",
    "uma": "3GPP 38.901 urban macro drop; delay spread drawn per drop",
}
MODULATIONS = ("qpsk", "qam16", "qam64")
# 38.214 table 5.1.3.1-1. QPSK uses index 5 (R = 379/1024): index 4 (R = 0.30)
# selects LDPC base graph 1 for TBs above 3824 bits, and BG1 below rate 1/3
# needs repetition, which Sionna does not implement.
MCS_PRESETS = {
    "qpsk": (1, 5),   # QPSK, coderate ≈ 0.37
    "qam16": (1, 14),  # 16QAM, coderate ≈ 0.54
    "qam64": (1, 20),  # 64QAM, coderate ≈ 0.55
}
CHANNEL_ESTIMATORS = (
    "perfect",
    "ls_nn",
    "ls_lin",
    "ls_lin_time_avg",
    "lmmse_ce",
    "lmmse_exp",
    "ls_hard_window",
    "ls_soft_window",
    "ls_fir",
    "denoise_nn",
    "lmmse_data",
    "lmmse_data_1d",
    "a_mmse",
    "ra_a_mmse",
)
ESTIMATOR_INFO = {
    "perfect": "true channel (genie)",
    "ls_nn": "DMRS least squares, nearest-neighbour interpolation",
    "ls_lin": "DMRS least squares, linear interpolation",
    "ls_lin_time_avg": "DMRS least squares, linear in frequency, averaged over the DMRS symbols",
    "lmmse_ce": "LMMSE with a TDL prior matched to the scenario (genie prior on CDL)",
    "lmmse_exp": "LMMSE with an exponential-PDP prior (robust, realistic)",
    "ls_hard_window": "LS denoised by a rectangular window in the delay domain",
    "ls_soft_window": "LS denoised by per-tap Wiener weights in the delay domain",
    "ls_fir": "LS + static 17-tap frequency FIR (EqDeepRx baseline)",
    "denoise_nn": "EqDeepRx DenoiseNN [trained]",
    "lmmse_data": "2D LMMSE with a covariance measured on training channels [trained]",
    "lmmse_data_1d": "1D (frequency) LMMSE with the measured covariance [trained]",
    "a_mmse": "A-MMSE: attention-learned fixed linear filters [trained]",
    "ra_a_mmse": "rank-adaptive A-MMSE, rank 6 [trained]",
}
# estimators that need trained weights / statistics from ce_model_dir
LEARNED_ESTIMATORS = ("denoise_nn", "lmmse_data", "lmmse_data_1d", "a_mmse", "ra_a_mmse")
# estimators registered at run time from outside the package (register_estimator)
PLUGIN_ESTIMATORS: dict[str, Callable[[Any, "SimConfig"], Any]] = {}
_LOADED_PLUGINS: dict[Path, Any] = {}
CHANNEL_ESTIMATOR_ALIASES = {
    "ls": "ls_lin",
    "lin": "ls_lin",
    "ls_linear": "ls_lin",
    "nn": "ls_nn",
    "nearest": "ls_nn",
    "lin_time_avg": "ls_lin_time_avg",
    "lmmse": "lmmse_ce",
    "lmmse_tdl": "lmmse_ce",
    "lmmse_robust": "lmmse_exp",
    "ideal": "perfect",
    "genie": "perfect",
    "true": "perfect",
    "hard_window": "ls_hard_window",
    "hard": "ls_hard_window",
    "hw": "ls_hard_window",
    "window": "ls_hard_window",
    "soft_window": "ls_soft_window",
    "soft": "ls_soft_window",
    "sw": "ls_soft_window",
}
IOT_COV_METHODS = ("perfect", "estimated", "residual", "incm_oas")
IOT_COV_INFO = {
    "perfect": "true interferer channels (genie)",
    "estimated": "sample covariance of the whole received grid minus N0 I (includes the serving signal)",
    "residual": "covariance of the DMRS residual y - H_hat p minus N0 I, wideband",
    "incm_oas": "DMRS residual covariance per band with OAS shrinkage (EqDeepRx), per subcarrier",
}
TX_POWER_NORMS = ("per_ue", "per_layer")
DEVICES = ("auto", "cpu", "cuda")
DEFAULT_DELAY_SPREAD = {
    "cdl-b": 100e-9,
    "cdl-c": 300e-9,
    "cdl-d": 100e-9,
    "umi": 129e-9,
    "uma": 363e-9,
}
RBG_SIZE = 4


def db_to_lin(value_db: float) -> float:
    """Power ratio from dB: 10^(x/10)."""
    return 10.0 ** (float(value_db) / 10.0)


def snrdb_to_noise_var(snr_db: float) -> float:
    """Noise variance N0 = 10^(-SNR_dB/10) per RX antenna and RE (unit signal power per RE)."""
    return 10.0 ** (-float(snr_db) / 10.0)


def as_float_list(values: Iterable[float] | float) -> list[float]:
    """A scalar or an iterable as a list of floats."""
    if isinstance(values, (int, float)):
        return [float(values)]
    return [float(v) for v in values]


def canonicalize_receiver_name(name: str) -> str:
    """Lower case, ``-`` -> ``_``, aliases resolved (``mmse_ideal`` -> ``ideal_mmse``)."""
    n = name.strip().lower().replace("-", "_")
    return RECEIVER_ALIASES.get(n, n)


def canonicalize_estimator_name(name: str) -> str:
    """Lower case, ``-`` -> ``_``, aliases resolved (``ls`` -> ``ls_lin``)."""
    n = name.strip().lower().replace("-", "_")
    return CHANNEL_ESTIMATOR_ALIASES.get(n, n)


def available_estimators() -> tuple[str, ...]:
    """Built-in estimators followed by those registered by plugins."""
    return CHANNEL_ESTIMATORS + tuple(PLUGIN_ESTIMATORS)


def register_estimator(
    name: str,
    factory: Callable[[Any, "SimConfig"], Any],
    info: str = "external estimator [plugin]",
) -> str:
    """Make ``name`` a channel estimator of this process.

    ``factory(transmitter, cfg)`` returns what the built-in estimators return:
    a callable ``(y, no) -> (h_hat, err_var)``.
    :func:`nr_ul_sim.channel_estimation.estimator_args` gives the DMRS
    arguments of the Sionna PUSCH estimators. Built-in names and aliases
    cannot be replaced; registering a plugin name again replaces it.
    """
    n = canonicalize_estimator_name(name)
    if not n or n in CHANNEL_ESTIMATORS or n in CHANNEL_ESTIMATOR_ALIASES:
        raise ValueError(f"Cannot register channel estimator {name!r}: name is built in")
    PLUGIN_ESTIMATORS[n] = factory
    ESTIMATOR_INFO[n] = info
    return n


def load_estimator_plugin(path: str | Path) -> None:
    """Import a Python file that calls :func:`register_estimator`.

    The file's directory is put on ``sys.path`` so that the plugin can import
    its own modules. Loading the same file twice does nothing.
    """
    file = Path(path).expanduser().resolve()
    if file in _LOADED_PLUGINS:
        return
    if not file.is_file():
        raise ValueError(f"Estimator plugin {str(path)!r} is not a file")
    spec = importlib.util.spec_from_file_location(
        f"nr_ul_sim_plugin_{len(_LOADED_PLUGINS)}_{file.stem}", file
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import estimator plugin {str(path)!r}")
    if str(file.parent) not in sys.path:
        sys.path.insert(0, str(file.parent))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LOADED_PLUGINS[file] = module


def receiver_uses_perfect_csi(name: str, perfect_csi: bool = False) -> bool:
    """True if receiver ``name`` detects with the true channel (``ideal_mmse``, or ``perfect_csi``)."""
    return bool(perfect_csi) or canonicalize_receiver_name(name) == "ideal_mmse"


def detection_keys(
    receivers: Iterable[str], estimators: Iterable[str]
) -> list[tuple[str, str, str]]:
    """Map a sweep onto ``(result_key, receiver, estimator)``.

    One estimator → keys stay the receiver names (old campaigns). One receiver
    and several estimators → keys are the estimator names (CE study). Both
    vary → ``{receiver}_{estimator}``.
    """
    recs = tuple(canonicalize_receiver_name(r) for r in receivers)
    ests = tuple(canonicalize_estimator_name(e) for e in estimators) or ("ls_lin",)
    if len(ests) == 1:
        return [(r, r, ests[0]) for r in recs]
    if len(recs) == 1:
        return [(e, recs[0], e) for e in ests]
    return [(f"{r}_{e}", r, e) for r in recs for e in ests]


def parse_csv_floats(text: str) -> list[float]:
    """``"a,b,c"`` -> list, or an inclusive range ``"start:stop"`` / ``"start:stop:step"``.

    Range values are rounded to 10 decimals; the stop value is included up to
    a 1e-9 tolerance.
    """
    text = text.strip()
    if ":" in text and "," not in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            start, stop = parts
            step = 1.0
        elif len(parts) == 3:
            start, stop, step = parts
        else:
            raise ValueError(f"Invalid range '{text}'. Use start:stop:step.")
        if step == 0:
            raise ValueError("Range step must be non-zero.")
        values = []
        x = start
        if step > 0:
            while x <= stop + 1e-9:
                values.append(round(x, 10))
                x += step
        else:
            while x >= stop - 1e-9:
                values.append(round(x, 10))
                x += step
        return values
    return [float(p.strip()) for p in text.split(",") if p.strip()]


@dataclass
class SimConfig:
    """One link-level scenario and how to simulate it.

    SNR is per receive antenna and resource element for one UE (the channel has
    unit mean energy, ``N0 = 10^(-SNR/10)``). IoT is the total other-cell
    interference power per antenna relative to ``N0``; ``0`` means none.
    Invalid values raise ``ValueError`` on construction.

    Field groups (see the comments at each field):

    * scenario: channel model, delay spread, UE / antenna / layer counts, speed;
    * sweep: SNR list, IoT list (one SNR sweep per IoT value), interferers;
    * modulation and coding: modulation preset or explicit MCS table/index;
    * receiver: receivers, channel estimators, genie CSI, IRC covariance
      method, TX power normalisation and the estimator options (``ce_*``,
      ``incm_band_sc``);
    * carrier and resource grid: carrier, SCS, PRBs, FFT size, slot, DMRS;
    * Monte Carlo: batch size, stopping rule, BER/BLER targets, seed, device;
    * UMi / UMa drops: O2I model, path loss, shadow fading.

    ``__post_init__`` lower-cases and canonicalises names, turns the SNR/IoT
    values into float lists, loads ``ce_plugins`` and validates everything.
    Derived quantities are properties (``guard_carriers``, ``resolved_mcs``,
    ``layer_power_scale``, ...); :meth:`summary` is the resolved form stored
    in every result.
    """

    # --- scenario ------------------------------------------------------------
    channel: str = "cdl-c"                 # one of CHANNELS
    delay_spread_ns: float | None = None   # CDL RMS delay spread; None -> DEFAULT_DELAY_SPREAD
    num_ue: int = 1                        # co-scheduled UEs, 1..4
    num_rx_ant: int = 4                    # gNB antennas: 1, 2, 4, 8, 16, 32 or 64
    num_ue_ant: int | None = None          # UE antenna ports 1/2/4; None -> equal to the rank
    num_layers: int = 1                    # rank per UE, 1..2
    speed_kmh: float = 3.0                 # UE speed (Doppler and time prior of lmmse_*)
    # --- sweep ---------------------------------------------------------------
    snr_db: list[float] = field(default_factory=lambda: list(range(-20, 31, 2)))
    iot_db: list[float] = field(default_factory=lambda: [0.0])   # one SNR sweep per value
    num_interferers: int = 2               # interfering UEs sharing the IoT power
    # --- modulation and coding -------------------------------------------------
    modulation: str = "qpsk"               # one of MODULATIONS; selects MCS_PRESETS
    mcs_table: int | None = None           # override the preset table ...
    mcs_index: int | None = None           # ... and index (38.214 5.1.3.1)
    # --- receiver --------------------------------------------------------------
    receivers: tuple[str, ...] = RECEIVERS                 # subset of RECEIVERS
    channel_estimators: tuple[str, ...] = ("ls_lin",)      # see detection_keys
    perfect_csi: bool = False              # True: every receiver gets the true channel
    iot_cov: str = "perfect"               # one of IOT_COV_METHODS (IRC only)
    # "per_ue": every UE radiates unit power in total, split over its layers, so
    # the per-antenna SNR is the SNR of one UE. "per_layer": unit power per layer.
    # Codebook precoding (A ports > L layers, TPMI 0) multiplies this by
    # ‖W‖²_F = L/A: total UE power 0.5 for 2 ports rank 1, 0.25 for 4 ports
    # rank 1, so the received SNR is 3 / 6 dB below the nominal one.
    tx_power_norm: str = "per_ue"
    # Delay-domain window of the ls_hard_window / ls_soft_window estimators
    ce_window_pos_us: float = 3.0          # window after delay 0 [µs]
    ce_window_neg_us: float = 1.0          # window before delay 0 [µs]
    ce_soft_threshold: float = 1.5         # a in g = max(P - a·σ², 0) / P
    ce_soft_noise_mode: str = "outside"     # empirical background; thermal reproduces old runs
    ce_soft_within_window: bool = False    # soft gain only inside the hard window
    ce_time_interp: str = "linear"         # "linear" or "avg" across DMRS symbols
    # RMS delay spread of the exponential PDP prior of lmmse_exp [ns]; None -> scenario value
    ce_lmmse_prior_ds_ns: float | None = None
    # trained models of the paper estimators (None -> <repo>/models/paper_ce)
    ce_model_dir: str | None = None
    # Python files that register extra estimators (load_estimator_plugin)
    ce_plugins: tuple[str, ...] = ()
    # INCM estimation band of --iot-cov incm_oas [subcarriers] (EqDeepRx: 2 PRB)
    incm_band_sc: int = 24
    # --- carrier and resource grid ---------------------------------------------
    carrier_frequency: float = 3.5e9       # [Hz]
    subcarrier_spacing_khz: float = 30.0   # Δf
    num_prb: int = 68                      # allocation, F = 12 · num_prb used subcarriers
    fft_size: int = 1024                   # Nfft; Nfft - F guard bins
    num_ofdm_symbols: int = 14             # T, PUSCH symbols of the slot
    mapping_type: str = "A"                # PUSCH mapping type (DMRS position, 38.211 6.4.1.1.3)
    dmrs_additional_position: int = 1      # extra DMRS symbols (1: symbols 2 and 11)
    dmrs_length: int | None = None         # 1 or 2 symbols; None -> resolved_dmrs_length
    num_cdm_groups_without_data: int = 2   # 2: DMRS symbols carry no data, β = √2
    # --- Monte Carlo -------------------------------------------------------------
    # An SNR point stops when every curve has both error targets, or at max_mc_iter.
    batch_size: int = 4                    # slots per iteration
    max_mc_iter: int = 50                  # batches per SNR point at most
    num_target_bit_errors: int = 200       # early stop: bit errors of every curve ...
    num_target_block_errors: int = 20      # ... and block errors of every curve
    target_ber: float = 0.01               # working point: SNR where BER crosses this
    target_bler: float = 0.1               # BLER working point
    seed: int = 42                         # torch, numpy and Sionna seed
    # "auto": CUDA when usable, else CPU. "cpu" / "cuda": exactly that device;
    # "cuda" raises instead of falling back when CUDA cannot be used.
    device: str = "auto"
    # --- UMi / UMa drops -----------------------------------------------------------
    # The simulator normalises every link to unit energy, so path loss and
    # shadow fading do not change the received SNR.
    o2i_model: str = "low"                 # 38.901 O2I penetration loss model
    enable_pathloss: bool = False
    enable_shadow_fading: bool = False

    def __post_init__(self) -> None:
        self.channel = self.channel.lower()
        self.modulation = self.modulation.lower()
        self.iot_cov = self.iot_cov.lower()
        self.tx_power_norm = self.tx_power_norm.lower()
        self.ce_time_interp = self.ce_time_interp.lower()
        self.device = self.device.lower()
        self.receivers = tuple(canonicalize_receiver_name(r) for r in self.receivers)
        self.channel_estimators = tuple(
            canonicalize_estimator_name(e) for e in self.channel_estimators
        ) or ("ls_lin",)
        self.snr_db = as_float_list(self.snr_db)
        self.iot_db = as_float_list(self.iot_db)
        self.ce_plugins = tuple(str(p) for p in self.ce_plugins)
        for plugin in self.ce_plugins:
            load_estimator_plugin(plugin)

        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {self.channel}")
        if self.modulation not in MODULATIONS:
            raise ValueError(f"modulation must be one of {MODULATIONS}")
        if not 1 <= self.num_ue <= 4:
            raise ValueError("num_ue must be in 1..4")
        if not 1 <= self.num_layers <= 2:
            raise ValueError("num_layers (rank) must be 1 or 2")
        if self.num_rx_ant < 1:
            raise ValueError("num_rx_ant must be positive")
        if self.iot_cov not in IOT_COV_METHODS:
            raise ValueError(f"iot_cov must be one of {IOT_COV_METHODS}")
        if self.tx_power_norm not in TX_POWER_NORMS:
            raise ValueError(f"tx_power_norm must be one of {TX_POWER_NORMS}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if self.ce_time_interp not in ("linear", "avg"):
            raise ValueError("ce_time_interp must be 'linear' or 'avg'")
        if self.ce_soft_noise_mode not in ("outside", "thermal"):
            raise ValueError("ce_soft_noise_mode must be 'outside' or 'thermal'")
        if self.incm_band_sc < 1:
            raise ValueError("incm_band_sc must be positive")
        if self.ce_window_pos_us < 0 or self.ce_window_neg_us < 0:
            raise ValueError("CE window lengths must be non-negative")
        unknown = [r for r in self.receivers if r not in RECEIVERS]
        if unknown:
            raise ValueError(f"Unknown receivers {unknown}; choose from {RECEIVERS}")
        known_ce = available_estimators()
        unknown_ce = [e for e in self.channel_estimators if e not in known_ce]
        if unknown_ce:
            raise ValueError(
                f"Unknown channel estimators {unknown_ce}; choose from {known_ce}"
            )
        if self.num_prb * 12 > self.fft_size:
            raise ValueError(
                f"{self.num_prb} PRBs need {self.num_prb * 12} subcarriers, "
                f"larger than FFT size {self.fft_size}"
            )
        max_ports = 8 if self.resolved_dmrs_length == 2 else 4
        if self.num_ue * self.num_layers > max_ports:
            raise ValueError(
                f"Total layers {self.num_ue * self.num_layers} exceed "
                f"DMRS Type-1 ports ({max_ports})."
            )

    @property
    def num_used_subcarriers(self) -> int:
        """F = 12 · num_prb occupied subcarriers."""
        return int(self.num_prb) * 12

    @property
    def num_rbg(self) -> int:
        """Number of complete resource-block groups of ``RBG_SIZE`` PRBs."""
        return int(self.num_prb) // RBG_SIZE

    @property
    def guard_carriers(self) -> tuple[int, int]:
        """(left, right) unused FFT bins, ``Nfft - F`` split evenly (extra bin on the right)."""
        unused = self.fft_size - self.num_used_subcarriers
        left = unused // 2
        return left, unused - left

    @property
    def speed_mps(self) -> float:
        """UE speed [m/s]."""
        return float(self.speed_kmh) / 3.6

    @property
    def delay_spread(self) -> float:
        """RMS delay spread [s]: ``delay_spread_ns`` or the channel's default."""
        if self.delay_spread_ns is not None:
            return float(self.delay_spread_ns) * 1e-9
        return DEFAULT_DELAY_SPREAD[self.channel]

    @property
    def resolved_ue_ant(self) -> int:
        """UE antenna ports A: ``num_ue_ant`` or, if unset, equal to the rank."""
        if self.num_ue_ant is not None:
            return int(self.num_ue_ant)
        return 2 if self.num_layers == 2 else 1

    @property
    def resolved_dmrs_length(self) -> int:
        """DMRS length: ``dmrs_length``, else double-symbol only when more than 4 ports are needed.

        Single-symbol DMRS type 1 has 4 ports (2 CDM groups x 2 frequency OCCs);
        double-symbol adds the time OCC for 8.
        """
        if self.dmrs_length is not None:
            return int(self.dmrs_length)
        return 2 if self.num_ue * self.num_layers > 4 else 1

    @property
    def resolved_mcs(self) -> tuple[int, int]:
        """(MCS table, MCS index) of 38.214 5.1.3.1: the modulation preset, overridable."""
        table, index = MCS_PRESETS[self.modulation]
        if self.mcs_table is not None:
            table = self.mcs_table
        if self.mcs_index is not None:
            index = self.mcs_index
        return int(table), int(index)

    @property
    def subcarrier_spacing(self) -> float:
        """Subcarrier spacing Δf [Hz]."""
        return float(self.subcarrier_spacing_khz) * 1e3

    @property
    def layer_power_scale(self) -> float:
        """Amplitude scale applied to every layer of a UE (unit total UE power).

        ``per_ue``: 1/√L, so the L unit-power layers sum to unit power.
        ``per_layer``: 1, every layer has unit power (L times the UE power).
        Applied to the whole grid (data and DMRS) and to the true channel.
        """
        if self.tx_power_norm == "per_ue":
            return 1.0 / float(self.num_layers) ** 0.5
        return 1.0

    @property
    def num_interferer_streams(self) -> int:
        """N_I = interferers x UE antennas: independent unit-power interferer streams."""
        return int(self.num_interferers) * int(self.resolved_ue_ant)

    def summary(self) -> dict[str, Any]:
        """Resolved configuration, stored as ``campaign["config"]`` in every result.

        Values are the resolved ones (e.g. ``delay_spread_ns`` from the
        channel default, ``num_ue_ant`` from the rank, ``mcs_table`` /
        ``mcs_index`` from the preset); ``channel_estimator`` is the
        comma-joined estimator list, or ``"perfect"`` with ``perfect_csi``.
        """
        table, index = self.resolved_mcs
        left, right = self.guard_carriers
        return {
            "channel": self.channel,
            "delay_spread_ns": self.delay_spread * 1e9,
            "num_ue": self.num_ue,
            "num_rx_ant": self.num_rx_ant,
            "num_ue_ant": self.resolved_ue_ant,
            "rank": self.num_layers,
            "speed_kmh": self.speed_kmh,
            "snr_db": self.snr_db,
            "iot_db": self.iot_db,
            "num_interferers": self.num_interferers,
            "modulation": self.modulation,
            "mcs_table": table,
            "mcs_index": index,
            "receivers": list(self.receivers),
            "perfect_csi": self.perfect_csi,
            "channel_estimators": list(self.channel_estimators),
            "channel_estimator": (
                "perfect" if self.perfect_csi else ",".join(self.channel_estimators)
            ),
            "iot_cov": self.iot_cov,
            "tx_power_norm": self.tx_power_norm,
            "ce_window_pos_us": self.ce_window_pos_us,
            "ce_window_neg_us": self.ce_window_neg_us,
            "ce_soft_threshold": self.ce_soft_threshold,
            "ce_soft_noise_mode": self.ce_soft_noise_mode,
            "ce_soft_within_window": self.ce_soft_within_window,
            "ce_time_interp": self.ce_time_interp,
            "ce_lmmse_prior_ds_ns": self.ce_lmmse_prior_ds_ns,
            "ce_model_dir": self.ce_model_dir,
            "ce_plugins": list(self.ce_plugins),
            "incm_band_sc": self.incm_band_sc,
            "carrier_frequency_hz": self.carrier_frequency,
            "subcarrier_spacing_khz": self.subcarrier_spacing_khz,
            "num_prb": self.num_prb,
            "num_used_subcarriers": self.num_used_subcarriers,
            "fft_size": self.fft_size,
            "guard_carriers": [left, right],
            "rbg_size": RBG_SIZE,
            "num_rbg": self.num_rbg,
            "dmrs_type": 1,
            "dmrs_length": self.resolved_dmrs_length,
            "dmrs_additional_position": self.dmrs_additional_position,
            "target_ber": self.target_ber,
            "target_bler": self.target_bler,
            "seed": self.seed,
        }
