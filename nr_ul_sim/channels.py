"""Channel models: 3GPP CDL links and UMi/UMa system-level drops (TR 38.901).

Second stage of the uplink chain (TX -> channel -> noise/interference -> CE ->
...). The functions here build Sionna channel models that return a channel
impulse response ``(a, tau)``; the simulator wraps them in Sionna
``GenerateOFDMChannel(..., normalize_channel=True)``, which samples the CIR on
every FFT bin and OFDM symbol, ``h [B, 1, RX, UE, A, T, Nfft]``, and scales
each (batch, UE) link to unit average energy per RE, E|h|² = 1 averaged over
RX antennas, UE antennas, symbols and all FFT bins. Path loss and shadow
fading of UMi/UMa are therefore normalised away per link; only the
small-scale structure (delay/angle spread, K-factor, LoS state) remains.

CDL (38.901 7.7.1): :func:`build_cdl_links` builds one Sionna ``CDL`` model
per transmitter with the configured delay spread and a fixed UE speed;
:class:`IndependentLinkChannel` draws them independently and stacks them on
the TX axis, so co-scheduled UEs (or interferers) see independent channels.

UMi / UMa (38.901 7.2-7.6): :func:`build_system_level_channel` builds one
Sionna system-level model for all transmitters; :func:`set_system_topology`
draws a new single-sector drop (UE positions, indoor state, velocities) for
every batch element, from which the LoS state and the large-scale parameters
(delay spread, angle spreads, ...) follow.

Antenna panels (:func:`make_array`, 38.901 7.3): the gNB uses the 38.901
element pattern, dual-polarised cross elements from 2 ports on; UEs are
omnidirectional. The same builders serve the serving UEs and the interferers.
"""

from __future__ import annotations

import torch
from sionna.phy.channel import ChannelModel

from .parameters import SimConfig

# Ports -> (rows, columns, polarisation, polarisation type) of a uniform panel;
# a dual-polarised element counts as two ports, so ports = rows · cols · pols.
_ARRAY_LAYOUT = {
    1: (1, 1, "single", "V"),
    2: (1, 1, "dual", "cross"),
    4: (1, 2, "dual", "cross"),
    8: (2, 2, "dual", "cross"),
    16: (2, 4, "dual", "cross"),
    32: (4, 4, "dual", "cross"),
    64: (4, 8, "dual", "cross"),
}


def make_array(num_ant: int, carrier_frequency: float, *, bs: bool):
    """38.901 antenna array with 1, 2, 4, 8, 16, 32 or 64 ports (gNB: 38.901 pattern, UE: omni).

    64 ports = 4 x 8 dual-polarized cross panel, the usual 64T64R gNB.
    Element spacing is Sionna's default (in wavelengths at ``carrier_frequency``).
    """
    from sionna.phy.channel.tr38901 import AntennaArray

    if num_ant not in _ARRAY_LAYOUT:
        raise ValueError(f"Unsupported antenna count {num_ant}; use one of {sorted(_ARRAY_LAYOUT)}")
    rows, cols, pol, ptype = _ARRAY_LAYOUT[num_ant]
    return AntennaArray(
        num_rows=rows,
        num_cols=cols,
        polarization=pol,
        polarization_type=ptype,
        antenna_pattern="38.901" if bs else "omni",
        carrier_frequency=carrier_frequency,
    )


class IndependentLinkChannel(ChannelModel):
    """Independent CDL realizations, stacked on the TX axis.

    Each link is a single-transmitter Sionna channel model. Calling the
    container calls every link in order (one random draw per link) and
    concatenates path coefficients ``a [B, 1, RX, 1, A, paths, time]`` on the
    TX axis (dim 3) and delays ``tau [B, 1, 1, paths]`` on dim 2, giving the
    layout of a single model with ``len(links)`` transmitters.
    """

    def __init__(self, links):
        super().__init__()
        if not links:
            raise ValueError("At least one link model is required")
        self.links = links

    def __call__(self, batch_size, num_time_steps, sampling_frequency):
        a_list, tau_list = [], []
        for link in self.links:
            a, tau = link(batch_size, num_time_steps, sampling_frequency)
            a_list.append(a)
            tau_list.append(tau)
        return torch.cat(a_list, dim=3), torch.cat(tau_list, dim=2)


def build_cdl_links(cfg: SimConfig, num_tx: int):
    """``num_tx`` independent CDL links with the configured delay spread and speed.

    Uplink direction (UE transmits, gNB receives). The CDL cluster delays are
    scaled to ``cfg.delay_spread``; the UE speed is fixed (min = max), so the
    Doppler spread is f_D = v · f_c / c.
    """
    from sionna.phy.channel.tr38901 import CDL

    letter = {"cdl-b": "B", "cdl-c": "C", "cdl-d": "D"}[cfg.channel]
    ut_array = make_array(cfg.resolved_ue_ant, cfg.carrier_frequency, bs=False)
    bs_array = make_array(cfg.num_rx_ant, cfg.carrier_frequency, bs=True)
    speed = cfg.speed_mps
    links = [
        CDL(
            model=letter,
            delay_spread=cfg.delay_spread,
            carrier_frequency=cfg.carrier_frequency,
            ut_array=ut_array,
            bs_array=bs_array,
            direction="uplink",
            min_speed=speed,
            max_speed=speed,
        )
        for _ in range(num_tx)
    ]
    return IndependentLinkChannel(links)


def build_system_level_channel(cfg: SimConfig):
    """Sionna UMi / UMa model; call :func:`set_system_topology` before generating.

    ``o2i_model`` selects the 38.901 outdoor-to-indoor penetration loss model;
    path loss and shadow fading are off by default (and, with the per-link
    channel normalisation of the simulator, do not change the received SNR).
    """
    from sionna.phy.channel.tr38901 import UMa, UMi

    kwargs = dict(
        carrier_frequency=cfg.carrier_frequency,
        o2i_model=cfg.o2i_model,
        ut_array=make_array(cfg.resolved_ue_ant, cfg.carrier_frequency, bs=False),
        bs_array=make_array(cfg.num_rx_ant, cfg.carrier_frequency, bs=True),
        direction="uplink",
        enable_pathloss=cfg.enable_pathloss,
        enable_shadow_fading=cfg.enable_shadow_fading,
    )
    if cfg.channel == "umi":
        return UMi(**kwargs)
    if cfg.channel == "uma":
        return UMa(**kwargs)
    raise ValueError(f"Not a system-level model: {cfg.channel}")


def set_system_topology(channel_model, cfg: SimConfig, batch_size: int, num_ut: int) -> None:
    """Draw a new single-sector drop of ``num_ut`` UEs for every batch element.

    Sionna's ``gen_single_sector_topology`` places the UEs randomly in one
    sector of the scenario (38.901 Table 7.2-1 geometry) with speed
    ``cfg.speed_mps``; ``set_topology`` then draws the LoS state and the
    large-scale parameters of every link. Topology tensors are (re)allocated
    only when ``(batch_size, num_ut)`` changes; the last allocation is
    remembered in ``channel_model._nrul_alloc``.
    """
    from sionna.phy.channel import gen_single_sector_topology

    key = (batch_size, num_ut)
    if getattr(channel_model, "_nrul_alloc", None) != key:
        if hasattr(channel_model, "allocate_topology_tensors"):
            channel_model.allocate_topology_tensors(
                batch_size=batch_size, num_bs=1, num_ut=num_ut
            )
        channel_model._nrul_alloc = key
    channel_model.set_topology(
        *gen_single_sector_topology(
            batch_size,
            num_ut,
            cfg.channel,
            min_ut_velocity=cfg.speed_mps,
            max_ut_velocity=cfg.speed_mps,
        )
    )
