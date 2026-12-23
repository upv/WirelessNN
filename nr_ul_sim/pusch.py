"""PUSCH transmitter: Sionna ``PUSCHTransmitter`` on a guard-padded FFT grid.

First stage of the uplink chain (TX -> channel -> noise/interference -> CE ->
detection -> demapping -> LDPC -> metrics). :func:`build_transmitter` returns
a frequency-domain Sionna ``PUSCHTransmitter`` for all co-scheduled UEs; the
simulator calls it as ``x, b = transmitter(B)``. Inside Sionna, per UE:

1. Random transport block ``b [B, UE, Nb]`` (``Nb`` = TB size from the MCS,
   38.214 5.1.3.2).
2. ``TBEncoder`` (38.212 6.2 / 7.2): TB CRC (CRC24A above 3824 bits, else
   CRC16), code-block segmentation with CRC24B per block when there is more
   than one, LDPC base graph 1 or 2 (chosen from TB size and target rate),
   rate matching (circular-buffer bit selection + bit interleaving, 38.212
   5.4.2) to the ``L · data_RE · Qm`` coded bits of the allocation, and
   scrambling with c_init = n_RNTI · 2^15 + n_ID (38.211 6.3.1.1).
3. Gray QAM mapping with unit average symbol energy (38.211 5.1).
4. Layer mapping (38.211 6.3.1.3): symbol i goes to layer i mod L,
   ``[B, UE, L, data_RE]``.
5. Resource-grid mapping: data on the non-DMRS REs, DMRS pilots on the DMRS
   REs, ``[B, UE, L, T, Nfft]`` (zeros on the guard bins after padding).
6. Codebook precoding when the UE has more antenna ports than layers
   (``A > L``): x_a = Σ_l W[a, l] x_l with W from 38.211 Tables 6.3.1.5-1..7,
   TPMI 0; output ``x [B, UE, A, T, Nfft]``. With ``A = L`` it is the identity
   ("non-codebook").

The per-UE power normalisation (``SimConfig.layer_power_scale``, ``1/√L`` per
layer by default) is applied afterwards by
:meth:`~nr_ul_sim.simulator.NRUplinkSimulator.transmit`. Note that the
38.211 codebook matrices carry their own normalisation (‖W‖²_F = L / A for
TPMI 0), so with ``A > L`` the radiated UE power is below 1.

DMRS (38.211 6.4.1.1.3), configuration type 1: port j of CDM group Δ ∈ {0, 1}
occupies subcarriers k = 4n + 2k' + Δ (k' ∈ {0, 1}), i.e. every second
subcarrier, ``P = F/2`` pilots per DMRS symbol and port. The two ports of a CDM
group share the REs and are separated by the frequency OCC w_f(k') = [+1, ±1]
(and, for double-symbol DMRS, the time OCC w_t(l')). Ports are assigned
consecutively: UE u uses ports ``u·L .. u·L + L - 1``. With two CDM groups
without data the DMRS symbols carry no PUSCH data and the pilots are boosted by
β = √2 (38.214 Table 6.2.2-1), so |p|² = 2 on the pilot REs and each DMRS
symbol has unit average power per port. Default slot: mapping type A,
14 symbols, DMRS on symbols 2 and 11 (one additional position).

Sionna builds the grid with ``fft_size = F = 12 · num_prb`` (no guards);
:func:`pad_transmitter_fft` rebuilds it with the configured FFT size and the
guard bins split evenly left/right, and :func:`strip_guard_subcarriers` goes
back from ``Nfft`` FFT bins to the ``F`` used subcarriers.
"""

from __future__ import annotations

from .parameters import SimConfig


def build_pusch_configs(cfg: SimConfig):
    """One Sionna ``PUSCHConfig`` per UE; UE ``u`` gets DMRS ports ``u*rank .. u*rank+rank-1``.

    All UEs share carrier, allocation (whole BWP, all symbols of the slot), DMRS
    and MCS. They differ only in their DMRS ports (so their pilots are
    orthogonal through CDM group and OCC) and in n_RNTI = u + 1, which gives
    each UE its own scrambling sequence.
    """
    from sionna.phy.nr import PUSCHConfig

    mcs_table, mcs_index = cfg.resolved_mcs
    num_ue_ant = cfg.resolved_ue_ant
    if num_ue_ant not in (1, 2, 4):
        raise ValueError("NR PUSCH antenna ports must be 1, 2, or 4")
    if cfg.num_layers > num_ue_ant:
        raise ValueError("num_layers cannot exceed the number of UE antenna ports")

    base = PUSCHConfig()
    base.carrier.subcarrier_spacing = cfg.subcarrier_spacing_khz
    base.carrier.n_size_grid = cfg.num_prb
    base.n_size_bwp = cfg.num_prb
    base.mapping_type = cfg.mapping_type
    base.symbol_allocation = [0, cfg.num_ofdm_symbols]
    base.num_antenna_ports = num_ue_ant
    base.num_layers = cfg.num_layers
    # More ports than layers needs a precoder; TPMI 0 is the first entry of the
    # 38.211 6.3.1.5 codebook (antenna selection for the default configurations).
    base.precoding = "codebook" if num_ue_ant > cfg.num_layers else "non-codebook"
    if num_ue_ant > cfg.num_layers:
        base.tpmi = 0
    base.dmrs.config_type = 1
    base.dmrs.length = cfg.resolved_dmrs_length
    base.dmrs.additional_position = cfg.dmrs_additional_position
    base.dmrs.num_cdm_groups_without_data = cfg.num_cdm_groups_without_data
    base.tb.mcs_table = mcs_table
    base.tb.mcs_index = mcs_index

    configs = []
    for ue in range(cfg.num_ue):
        pc = base.clone()
        start = ue * cfg.num_layers
        pc.dmrs.dmrs_port_set = list(range(start, start + cfg.num_layers))
        pc.n_rnti = ue + 1
        configs.append(pc)
    return configs


def pad_transmitter_fft(transmitter, cfg: SimConfig):
    """Sionna maps used PRBs only; rebuild the grid with FFT guards.

    Replaces the transmitter's ``ResourceGrid`` (``fft_size = F``) by one with
    ``fft_size = cfg.fft_size`` and ``cfg.guard_carriers`` zero bins, no DC
    null, the same pilot pattern, and a cyclic prefix scaled by
    ``Nfft / F``. Keeping the CP fraction keeps the OFDM symbol duration
    ``(Nfft + CP) / (Nfft · Δf)``, which sets the time evolution of the
    channel generated on this grid. The mapper is rebuilt for the new grid.
    No-op when there are no guard bins.
    """
    from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper

    old = transmitter.resource_grid
    used = old.fft_size
    if used != cfg.num_used_subcarriers:
        raise RuntimeError(
            f"PUSCH grid has {used} subcarriers, expected {cfg.num_used_subcarriers}"
        )
    if cfg.fft_size == used:
        return

    left, right = cfg.guard_carriers
    cp_samples = int(round(old.cyclic_prefix_length * cfg.fft_size / used))
    rg = ResourceGrid(
        num_ofdm_symbols=old.num_ofdm_symbols,
        fft_size=cfg.fft_size,
        subcarrier_spacing=old.subcarrier_spacing,
        num_tx=old.num_tx,
        num_streams_per_tx=old.num_streams_per_tx,
        cyclic_prefix_length=cp_samples,
        num_guard_carriers=(left, right),
        dc_null=False,
        pilot_pattern=transmitter.pilot_pattern,
        precision=transmitter.precision,
        device=transmitter.device,
    )
    transmitter._resource_grid = rg
    transmitter._resource_grid_mapper = ResourceGridMapper(
        rg, precision=transmitter.precision, device=transmitter.device
    )


def strip_guard_subcarriers(h, guard_carriers: tuple[int, int]):
    """Keep the used subcarriers of a tensor whose last axis is the FFT bin.

    ``[..., Nfft] -> [..., F]`` with ``F = Nfft - left - right``. Returns a
    view (no copy), or the input itself when there are no guards.
    """
    left, right = int(guard_carriers[0]), int(guard_carriers[1])
    if left <= 0 and right <= 0:
        return h
    return h[..., left : h.shape[-1] - right] if right else h[..., left:]


def build_transmitter(cfg: SimConfig):
    """Frequency-domain ``PUSCHTransmitter`` for all UEs on the padded FFT grid.

    The returned transmitter maps ``B -> (x [B, UE, A, T, Nfft] complex,
    b [B, UE, Nb] float bits)`` (see the module docstring for the chain).
    Sionna rejects code rates that would need LDPC repetition; that error is
    re-raised with the MCS and TB size so the user can choose another MCS.
    """
    from sionna.phy.nr import PUSCHTransmitter

    configs = build_pusch_configs(cfg)
    try:
        transmitter = PUSCHTransmitter(configs, output_domain="freq")
    except ValueError as exc:
        if "BG1" in str(exc) or "BG2" in str(exc):
            table, index = cfg.resolved_mcs
            raise ValueError(
                f"MCS table {table} index {index} gives target coderate "
                f"{configs[0].tb.target_coderate:.3f} for a {configs[0].tb_size}-bit TB, "
                "which needs LDPC repetition (BG1 below rate 1/3 or BG2 below 1/5); "
                "Sionna does not support it. Pick a higher --mcs-index or fewer PRBs."
            ) from exc
        raise
    pad_transmitter_fft(transmitter, cfg)
    return transmitter
