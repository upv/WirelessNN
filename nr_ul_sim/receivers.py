"""PUSCH receiver: channel estimators, linear MIMO detectors and the TB decoder.

Receiver half of the uplink chain (... -> CE -> detection -> demapping ->
LDPC -> metrics). :class:`PuschRx` holds one estimator per configured name and
one Sionna ``LinearDetector`` per receiver. MR, ZF and L-MMSE use Sionna's
equalisers; IRC is :class:`ExtraCovarianceLMMSE`, an L-MMSE whose noise
covariance is ``N0 I + R_iot`` with ``R_iot`` set per slot by the simulator.

Per slot the simulator calls :meth:`PuschRx.estimate` for every estimator and
:meth:`PuschRx.decode` for every (receiver, estimator) pair:

1. Channel estimation, ``y [B, 1, RX, T, Nfft] -> h_hat, err_var
   [B, 1, RX, UE, L, T, F]`` (see :mod:`nr_ul_sim.channel_estimation`).
2. ``LinearDetector`` preprocessing: guard bins removed, per data RE the
   model y = H x + n with ``y [RX]``, ``H [RX, UE·L]`` (all co-scheduled
   layers are detected jointly) and the disturbance covariance
   S = N0 I + diag(Σ_streams err_var), the CE error treated as extra white
   noise per RX antenna.
3. Linear equalisation, x̂ = diag(G H)^-1 G y (unbiased per stream) with
   a per-stream post-equalisation noise variance σ²_eff (for L-MMSE
   σ²_eff = 1 / diag(G H) - 1):

       mr          G = Hᴴ (matched filter)
       zf          G = (Hᴴ H)^-1 Hᴴ
       lmmse       G = Hᴴ (H Hᴴ + S)^-1
       ideal_mmse  lmmse with the true channel and err_var = 0
       irc         lmmse with S + R_iot; Sionna whitens first, C = chol(S + R_iot),
                   ỹ = C^-1 y, H̃ = C^-1 H, G = (H̃ᴴ H̃ + I)^-1 H̃ᴴ
       irc_real    irc with R_iot from the DMRS residual (incm_oas) of a
                   soft-window estimate

4. Max-log demapping of x̂ with σ²_eff, LLR(b) = (min_{c: b=0} |x̂ - c|² -
   min_{c: b=1} |x̂ - c|²) / σ²_eff (Sionna's LLR = ln P(b=1) / P(b=0)),
   ``[B, UE, L, data_RE · Qm]``.
5. Layer demapping back to codeword order, ``[B, UE, coded bits]``.
6. ``TBDecoder``: descrambling, rate recovery, LDPC belief propagation
   (Sionna default: 20 iterations, boxplus-phi), code-block CRC removal and TB
   CRC check, ``b_hat [B, UE, Nb]``.
"""

from __future__ import annotations

import numpy as np
import torch
from sionna.phy.mimo import StreamManagement, lmmse_equalizer
from sionna.phy.nr import LayerDemapper, TBDecoder
from sionna.phy.ofdm import LinearDetector

from .channel_estimation import build_estimator
from .parameters import SimConfig
from .pusch import strip_guard_subcarriers

# Estimators without a spatial prior, run over groups of receive antennas to bound memory.
ANTENNA_CHUNKED = ("lmmse_ce", "lmmse_exp")
ANTENNA_CHUNK = 2

# Receiver name -> Sionna equalizer of LinearDetector (irc / irc_real use ExtraCovarianceLMMSE).
EQUALIZER_BY_NAME = {
    "mr": "mf",
    "lmmse": "lmmse",
    "ideal_mmse": "lmmse",
    "zf": "zf",
}


class ExtraCovarianceLMMSE:
    """LMMSE with S = N0 I + R_iot. R_iot is [batch, rx, rx].

    A Sionna-compatible equalizer callable: ``LinearDetector`` passes the
    disturbance covariance S it built (N0 I + CE error), this class adds the
    interference covariance stored by :meth:`set_covariance` and calls
    Sionna's ``lmmse_equalizer`` with whitening. One instance is shared by the
    ``irc`` and ``irc_real`` detectors; the simulator sets the covariance right
    before each detection (``0.0`` for the other receivers).
    """

    def __init__(self):
        self.r_int = 0.0

    def set_covariance(self, r_int: torch.Tensor | float) -> None:
        """Store R_iot: ``[B, RX, RX]`` (wideband), ``[B, F, RX, RX]`` (per subcarrier) or ``0.0``."""
        self.r_int = r_int

    def __call__(self, y, h, s, precision=None, **kwargs):
        """Equalize with S = N0 I + CE error, plus the stored interference covariance.

        y: [B, 1, T, F, RX] received vectors (Sionna detector layout)
        h: [B, 1, T, F, RX, UE·L] channel matrices
        s: [B, 1, T, F, RX, RX] noise-plus-CE covariance
        returns (x_hat, no_eff), both [B, 1, T, F, UE·L]
        """
        r = self.r_int
        if torch.is_tensor(r):
            r = r.to(device=s.device, dtype=s.dtype)
            # [B, rx, rx] wideband or [B, num_sc, rx, rx] per subcarrier,
            # broadcast as [B, 1, 1, 1, RX, RX] or [B, 1, 1, F, RX, RX].
            r = r.reshape(r.shape[0], *([1] * (s.ndim - r.ndim)), *r.shape[1:])
            s = s + r
        return lmmse_equalizer(y, h, s, whiten_interference=True, precision=precision)


def _precoding_w(transmitter):
    """Codebook precoding matrix of the transmitter, or None without precoding.

    Returns W as ``[UE, 1, 1, A, L]``, broadcastable against a channel in
    ``[B, 1, UE, T, F, RX, A]`` layout.
    """
    if transmitter._precoding != "codebook":
        return None
    w = getattr(transmitter._precoder, "_w", None)
    if w is None:
        return None
    from sionna.phy.utils import insert_dims

    return insert_dims(w, 2, 1)


def effective_channel(h, guard_carriers, w=None, scale: float = 1.0):
    """True H on used subcarriers, times codebook W if present and the layer power scale.

    This is what a perfect DMRS estimator would return, because the DMRS is
    precoded and scaled like the data: per RE, H_eff [RX, L] = scale · H [RX, A] · W [A, L].

    h: [B, 1, RX, UE, A, T, Nfft] frequency-domain channel on the FFT grid.
    returns [B, 1, RX, UE, L, T, F] after guard removal, precoding and power scale.
    """
    h = strip_guard_subcarriers(h, guard_carriers)  # [B, 1, RX, UE, A, T, F]
    if w is not None:
        # UE ports last for the matmul with W, then back to Sionna order.
        h = h.permute(0, 1, 3, 5, 6, 2, 4)  # [B, 1, UE, T, F, RX, A]
        h = torch.matmul(h, w)  # [B, 1, UE, T, F, RX, L]
        h = h.permute(0, 1, 5, 2, 6, 3, 4)  # [B, 1, RX, UE, L, T, F]
    if scale != 1.0:
        h = h * scale
    return h


def pilot_grid(pilot_pattern) -> torch.Tensor:
    """DMRS symbols on the effective grid: [num_tx, num_streams, num_sym, num_sc].

    ``[UE, L, T, F]`` complex: the pilot (with OCC sign and β = √2) on its
    DMRS REs, zero elsewhere (data REs and the other CDM group's subcarriers).
    Used to rebuild the received DMRS, Σ_{UE, L} ĥ p, for the residual covariance.
    """
    mask = pilot_pattern.mask.cpu().numpy()
    pilots = pilot_pattern.pilots.cpu().numpy()
    grid = np.zeros(mask.shape, dtype=pilots.dtype)
    for t in range(mask.shape[0]):
        for s in range(mask.shape[1]):
            grid[t, s][np.where(mask[t, s])] = pilots[t, s]
    return torch.as_tensor(grid)


class PuschRx:
    """One or more DMRS channel estimators, then linear MIMO + TB decode.

    Attributes used by the simulator: ``estimators`` (name -> callable, or
    ``None`` for perfect), ``detectors`` (receiver name -> ``LinearDetector``),
    ``irc_eq`` (the shared :class:`ExtraCovarianceLMMSE`), ``w`` (codebook W or
    ``None``), ``pilot_grid [UE, L, T, F]``, ``dmrs_syms`` (DMRS symbol
    indices) and ``real_cov_estimator`` (soft-window estimator of ``irc_real``).
    """

    def __init__(self, transmitter, cfg: SimConfig):
        # One receiver (the gNB) detects all UEs; every UE sends L streams.
        sm = StreamManagement(np.ones([1, cfg.num_ue], dtype=bool), cfg.num_layers)
        bits = transmitter._num_bits_per_symbol
        bits = int(bits.reshape(-1)[0] if hasattr(bits, "reshape") else bits)
        self.irc_eq = ExtraCovarianceLMMSE()
        self.w = _precoding_w(transmitter)
        self.pilot_grid = pilot_grid(transmitter.pilot_pattern)
        self.dmrs_syms = [
            int(s) for s in np.where(self.pilot_grid[0, 0].abs().numpy().any(axis=1))[0]
        ]
        self.estimators = {
            name: build_estimator(name, transmitter, cfg)
            for name in cfg.channel_estimators
        }
        # irc_real measures its covariance on a soft-window estimate of its own,
        # whatever CSI the detector uses; reuse the configured one if there is one.
        self.real_cov_estimator = None
        if "irc_real" in cfg.receivers:
            if "ls_soft_window" in self.estimators:
                self.real_cov_estimator = self.estimators["ls_soft_window"]
            else:
                self.real_cov_estimator = build_estimator("ls_soft_window", transmitter, cfg)
        self.detectors = {}
        for name in cfg.receivers:
            self.detectors[name] = LinearDetector(
                equalizer=self.irc_eq if name in ("irc", "irc_real") else EQUALIZER_BY_NAME[name],
                output="bit",
                demapping_method="maxlog",
                resource_grid=transmitter.resource_grid,
                stream_management=sm,
                constellation_type="qam",
                num_bits_per_symbol=bits,
            )
        self.layer_demapper = LayerDemapper(transmitter._layer_mapper, num_bits_per_symbol=bits)
        self.tb_decoder = TBDecoder(transmitter._tb_encoder)

    def estimate(self, y, no, name: str | None = None):
        """``(h_hat, err_var)`` of one DMRS estimator (default: the first non-perfect one).

        y:       [B, 1, RX, T, Nfft] received FFT grid
        no:      N0 (float or tensor broadcastable to [B, 1, RX])
        h_hat:   [B, 1, RX, UE, L, T, F] estimate on used subcarriers
        err_var: estimation error variance, broadcastable to h_hat
        """
        if name is None:
            name = next((n for n in self.estimators if n != "perfect"), None)
            if name is None:
                raise ValueError("no DMRS estimator configured")
        estimator = self.estimators[name]
        if estimator is None:
            raise ValueError("perfect CSI is the true channel, not a DMRS estimator")
        if not torch.is_tensor(no):
            no = torch.tensor(no, device=y.device, dtype=y.real.dtype)

        if name in ANTENNA_CHUNKED and y.shape[2] > ANTENNA_CHUNK:
            # Sionna's LMMSE interpolator holds [pilots x subcarriers] matrices for
            # every receive antenna; its prior is time x frequency only, so the
            # antennas are independent and can be estimated in groups.
            # The RX groups are concatenated back on the RX axis; err_var is
            # concatenated too unless it is broadcast over RX (size 1).
            parts = [
                estimator(y[:, :, a : a + ANTENNA_CHUNK], no)
                for a in range(0, y.shape[2], ANTENNA_CHUNK)
            ]
            h_hat = torch.cat([h for h, _ in parts], 2)
            err_var = parts[0][1]
            if err_var.shape[2] > 1:
                err_var = torch.cat([e for _, e in parts], 2)
        else:
            h_hat, err_var = estimator(y, no)

        if name == "ls_lin_time_avg" and len(self.dmrs_syms) > 1:
            # Sionna averages the estimates of all DMRS symbols but keeps the
            # single-symbol error variance; the average of n independent
            # estimates has 1/n of it.
            err_var = err_var / len(self.dmrs_syms)
        return h_hat, err_var

    def decode(self, y, h_hat, err_var, no, name: str):
        """Equalise and demap with receiver ``name``, then LDPC-decode: transport-block bits.

        y:     [B, 1, RX, T, Nfft]
        h_hat: [B, 1, RX, UE, L, T, F]
        returns [B, UE, Nb] decoded transport-block bits

        The IRC covariance must have been set on ``irc_eq`` before (the
        simulator does this in :meth:`~nr_ul_sim.simulator.NRUplinkSimulator.detect`).
        """
        # Equalise + max-log demap, LLRs of the data REs: [B, UE, L, data_RE · Qm].
        llr = self.detectors[name](y, h_hat, err_var, no)
        # Layers back to codeword order: [B, UE, coded bits].
        llr = self.layer_demapper(llr)
        # Descramble, rate-recover, LDPC-decode, check CRC: [B, UE, Nb].
        b_hat, _crc = self.tb_decoder(llr)
        return b_hat


def build_receivers(transmitter, cfg: SimConfig) -> PuschRx:
    """Receiver chain matching ``transmitter`` for the receivers and estimators of ``cfg``."""
    return PuschRx(transmitter, cfg)
