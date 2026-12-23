"""Command line of the link simulator: ``python -m nr_ul_sim [options]``.

Parses the options into a :class:`~nr_ul_sim.parameters.SimConfig`, runs the
sweep and saves the campaign JSON and figures. ``--help`` lists every option,
``--list`` everything that can be simulated.

Flow of :func:`main`: argv -> :func:`join_signed_values` -> argparse
(:func:`build_parser`) -> :func:`config_from_args` (names canonicalised,
plugins loaded, ``--quick`` overrides) -> ``NRUplinkSimulator(cfg).run()``
(for every IoT, an SNR sweep of the full chain TX -> channel -> interference
+ noise -> CE -> detection -> LDPC for every receiver / estimator) ->
:func:`save_campaign`. SNR is per RX antenna and RE, N0 = 10^(-SNR_dB/10);
IoT is the total other-cell interference power per antenna relative to N0,
0 meaning no interference.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from .parameters import (
    CHANNEL_ESTIMATOR_ALIASES,
    CHANNEL_ESTIMATORS,
    CHANNEL_INFO,
    CHANNELS,
    DEVICES,
    ESTIMATOR_INFO,
    IOT_COV_INFO,
    IOT_COV_METHODS,
    MCS_PRESETS,
    MODULATIONS,
    RECEIVER_INFO,
    RECEIVERS,
    TX_POWER_NORMS,
    SimConfig,
    available_estimators,
    canonicalize_estimator_name,
    canonicalize_receiver_name,
    load_estimator_plugin,
    parse_csv_floats,
)
from .plotting import save_campaign_plots
from .simulator import NRUplinkSimulator

# Options whose value may start with a minus sign ("--snr-db -20:30:2").
# argparse would read "-20:30:2" as an option, so the pair is joined with "=".
_SIGNED_VALUE_OPTIONS = {
    "--snr-db", "--iot-db", "--delay-spread-ns", "--speed-kmh", "--target-ber",
    "--target-bler", "--carrier-ghz", "--ce-window-pos-us", "--ce-window-neg-us",
    "--ce-soft-threshold",
}


def join_signed_values(argv: list[str]) -> list[str]:
    """Turn ``--snr-db -20:30:2`` into ``--snr-db=-20:30:2`` so argparse accepts it."""
    out: list[str] = []
    skip = False
    for i, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if arg in _SIGNED_VALUE_OPTIONS and nxt is not None and re.match(r"^-\d", nxt):
            out.append(f"{arg}={nxt}")
            skip = True
        else:
            out.append(arg)
    return out


EXAMPLES = """\
examples:
  python -m nr_ul_sim --quick                                   few-second smoke run
  python -m nr_ul_sim --list                                    what can be simulated
  python -m nr_ul_sim --channel cdl-c --num-ue 2 --modulation qam16 \\
      --snr-db -6:26:2 --iot-db 0,10 --receivers lmmse,irc --estimators ls_lin
  python -m nr_ul_sim --channel uma --receivers irc \\
      --estimators perfect,ls_lin,lmmse_exp,ls_soft_window        channel-estimator study

Results (JSON + BER/BLER and working-point figures) go to --outdir.
docs/TUTORIAL.md walks through everything.
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nr_ul_sim",
        description="5G NR PUSCH uplink link-level simulation (Sionna): BER/BLER versus SNR "
                    "and the working point of every receiver and channel estimator.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--list", action="store_true",
                   help="Print the channels, modulations, receivers and estimators, then exit")
    p.add_argument("--quick", action="store_true",
                   help="Tiny smoke run: SNR -10/0/10 dB, no IoT, 2 slots per point, 8 PRB "
                        "(12 with --ce-plugin, as Channelformer and ce_zoo need; --num-prb wins)")
    p.add_argument("--outdir", default="results", help="Where the JSON and figures go")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=DEVICES, default="auto",
                   help="auto: CUDA when usable, else CPU; cuda fails instead of falling back")

    g = p.add_argument_group("scenario")
    g.add_argument("--channel", default="cdl-c", choices=list(CHANNELS))
    g.add_argument("--delay-spread-ns", type=float, default=None,
                   help="CDL RMS delay spread [ns] (UMi/UMa draw their own)")
    g.add_argument("--num-ue", type=int, default=1, help="Co-scheduled UEs, 1-4")
    g.add_argument("--rank", type=int, default=1, dest="num_layers", help="Layers per UE, 1-2")
    g.add_argument("--num-rx-ant", type=int, default=4, help="gNB antennas: 1, 2, 4, 8, 16, 32 or 64")
    g.add_argument("--num-ue-ant", type=int, default=None, help="UE ports 1/2/4; default from rank")
    g.add_argument("--speed-kmh", type=float, default=3.0)
    g.add_argument("--tx-power-norm", default="per_ue", choices=list(TX_POWER_NORMS),
                   help="per_ue: unit total power per UE; per_layer: unit power per layer")

    g = p.add_argument_group("sweep")
    g.add_argument("--snr-db", default="-20:30:2",
                   help="Per-antenna SNR [dB]: comma list or start:stop:step")
    g.add_argument("--iot-db", default="0,10,20",
                   help="Other-cell interference over thermal [dB], comma list; 0 = no interferer")
    g.add_argument("--num-interferers", type=int, default=2,
                   help="Interfering UEs sharing the IoT power")

    g = p.add_argument_group("modulation and coding")
    g.add_argument("--modulation", default="qpsk", choices=list(MODULATIONS),
                   help="Selects a preset MCS (see --list)")
    g.add_argument("--mcs-index", type=int, default=None, help="Override the preset MCS index")
    g.add_argument("--mcs-table", type=int, default=None, help="Override the preset MCS table")

    g = p.add_argument_group("receiver")
    g.add_argument("--receivers", default=",".join(RECEIVERS),
                   help="Comma list: " + ",".join(RECEIVERS))
    g.add_argument("--estimators", default="ls_lin", dest="channel_estimators",
                   help="Comma list: " + ",".join(CHANNEL_ESTIMATORS))
    g.add_argument("--perfect-csi", action="store_true",
                   help="Give every receiver the true channel")
    g.add_argument("--iot-cov", default="perfect", choices=list(IOT_COV_METHODS),
                   help="Interference covariance used by IRC")
    g.add_argument("--incm-band-sc", type=int, default=24,
                   help="Subcarriers per INCM band for --iot-cov incm_oas")

    g = p.add_argument_group("channel-estimator options")
    g.add_argument("--ce-window-pos-us", type=float, default=3.0,
                   help="Delay-domain window after the first tap [us] (windowed CE)")
    g.add_argument("--ce-window-neg-us", type=float, default=1.0,
                   help="Delay-domain window before the first tap [us] (windowed CE)")
    g.add_argument("--ce-soft-threshold", type=float, default=1.5,
                   help="Soft window: tap kept when its power exceeds this multiple of the noise")
    g.add_argument("--ce-soft-noise-mode", default="outside", choices=["outside", "thermal"],
                   help="Soft window: estimate noise+interference outside delay window, or old thermal-only mode")
    g.add_argument("--ce-soft-within-window", action="store_true",
                   help="Soft window: also zero every tap outside the hard window")
    g.add_argument("--ce-time-interp", default="linear", choices=["linear", "avg"],
                   help="Windowed CE: interpolation over OFDM symbols")
    g.add_argument("--ce-lmmse-prior-ds-ns", type=float, default=None,
                   help="RMS delay spread of the exponential-PDP prior of lmmse_exp (default: scenario value)")
    g.add_argument("--ce-model-dir", default=None,
                   help="Trained paper estimators (default: models/paper_ce)")
    g.add_argument("--ce-plugin", action="append", default=[], metavar="FILE",
                   help="Python file that registers extra estimators with "
                        "nr_ul_sim.parameters.register_estimator; repeatable")

    g = p.add_argument_group("carrier and resource grid")
    g.add_argument("--carrier-ghz", type=float, default=3.5)
    g.add_argument("--num-prb", type=int, default=None, help="Allocated PRBs (default 68 = 25 MHz at 30 kHz)")
    g.add_argument("--fft-size", type=int, default=1024)
    g.add_argument("--mapping-type", choices=("A", "B"), default="A", help="PUSCH mapping type")
    g.add_argument("--num-ofdm-symbols", type=int, default=14, help="PUSCH symbols per slot")
    g.add_argument("--dmrs-additional-position", type=int, default=1, choices=(0, 1, 2, 3),
                   help="DMRS additional position (number of extra DMRS symbols)")

    g = p.add_argument_group(
        "Monte Carlo",
        "An SNR point stops when every curve reached both error targets, or at --max-mc-iter.")
    g.add_argument("--batch-size", type=int, default=2, help="Slots per iteration")
    g.add_argument("--max-mc-iter", type=int, default=20, help="Iterations per SNR point at most")
    g.add_argument("--num-target-bit-errors", type=int, default=200)
    g.add_argument("--num-target-block-errors", type=int, default=20)
    g.add_argument("--target-ber", type=float, default=0.01, help="BER of the working point")
    g.add_argument("--target-bler", type=float, default=0.1, help="BLER of the BLER working point")
    return p


def describe_options() -> str:
    """Text of ``--list``: everything that can be simulated, one line each."""
    def block(title: str, info: dict[str, str]) -> list[str]:
        width = max(len(k) for k in info)
        return [title] + [f"  {k:{width}s}  {v}" for k, v in info.items()] + [""]

    mcs = {
        m: f"MCS table {t}, index {i}" for m, (t, i) in MCS_PRESETS.items()
    }
    aliases = {v: [] for v in CHANNEL_ESTIMATORS}
    for alias, name in CHANNEL_ESTIMATOR_ALIASES.items():
        aliases[name].append(alias)
    lines = block("Channels (--channel)", CHANNEL_INFO)
    lines += block("Modulations (--modulation)", mcs)
    lines += block("Receivers (--receivers)", RECEIVER_INFO)
    lines += block("Channel estimators (--estimators)", ESTIMATOR_INFO)
    lines += block("IRC interference covariance (--iot-cov)", IOT_COV_INFO)
    lines.append("Estimator aliases: " + "; ".join(
        f"{name} = {', '.join(a)}" for name, a in aliases.items() if a))
    return "\n".join(lines)


def config_from_args(args: argparse.Namespace) -> SimConfig:
    """SimConfig from parsed options; exits on unknown receivers or estimators.

    Estimator plugins are loaded before the estimator names are checked.
    ``--quick`` then overrides the sweep (SNR -10/0/10 dB, IoT 0, one slot
    per iteration, at most two iterations) and, unless ``--num-prb`` is
    given, the allocation (8 PRB, 12 with plugins).
    """
    receivers = tuple(
        canonicalize_receiver_name(r) for r in args.receivers.split(",") if r.strip()
    )
    unknown = [r for r in receivers if r not in RECEIVERS]
    if unknown:
        raise SystemExit(f"Unknown receivers {unknown}")
    estimators = tuple(
        canonicalize_estimator_name(e)
        for e in args.channel_estimators.split(",") if e.strip()
    )
    for plugin in args.ce_plugin:
        load_estimator_plugin(plugin)
    unknown_ce = [e for e in estimators if e not in available_estimators()]
    if unknown_ce:
        raise SystemExit(f"Unknown channel estimators {unknown_ce}")

    cfg = SimConfig(
        channel=args.channel,
        delay_spread_ns=args.delay_spread_ns,
        num_ue=args.num_ue,
        num_rx_ant=args.num_rx_ant,
        num_ue_ant=args.num_ue_ant,
        num_layers=args.num_layers,
        speed_kmh=args.speed_kmh,
        snr_db=parse_csv_floats(args.snr_db),
        iot_db=parse_csv_floats(args.iot_db),
        num_interferers=args.num_interferers,
        modulation=args.modulation,
        mcs_table=args.mcs_table,
        mcs_index=args.mcs_index,
        receivers=receivers,
        channel_estimators=estimators,
        perfect_csi=args.perfect_csi,
        iot_cov=args.iot_cov,
        tx_power_norm=args.tx_power_norm,
        ce_window_pos_us=args.ce_window_pos_us,
        ce_window_neg_us=args.ce_window_neg_us,
        ce_soft_threshold=args.ce_soft_threshold,
        ce_soft_noise_mode=args.ce_soft_noise_mode,
        ce_soft_within_window=args.ce_soft_within_window,
        ce_time_interp=args.ce_time_interp,
        ce_lmmse_prior_ds_ns=args.ce_lmmse_prior_ds_ns,
        ce_model_dir=args.ce_model_dir,
        ce_plugins=tuple(args.ce_plugin),
        incm_band_sc=args.incm_band_sc,
        carrier_frequency=args.carrier_ghz * 1e9,
        num_prb=68 if args.num_prb is None else args.num_prb,
        fft_size=args.fft_size,
        mapping_type=args.mapping_type,
        num_ofdm_symbols=args.num_ofdm_symbols,
        dmrs_additional_position=args.dmrs_additional_position,
        batch_size=args.batch_size,
        max_mc_iter=args.max_mc_iter,
        num_target_bit_errors=args.num_target_bit_errors,
        num_target_block_errors=args.num_target_block_errors,
        target_ber=args.target_ber,
        target_bler=args.target_bler,
        seed=args.seed,
        device=args.device,
    )
    if args.quick:
        if args.num_prb is None:
            cfg.num_prb = 12 if args.ce_plugin else 8
        cfg.snr_db = [-10.0, 0.0, 10.0]
        cfg.iot_db = [0.0]
        cfg.batch_size = 1
        cfg.max_mc_iter = 2
        cfg.num_target_bit_errors = 1
        cfg.num_target_block_errors = 1
    return cfg


def save_campaign(campaign: dict, outdir: Path) -> tuple[Path, list[Path]]:
    """Write ``<channel>_<modulation>_ue<N>_r<rank>_<timestamp>.json`` and its figures."""
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = campaign["config"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{cfg['channel']}_{cfg['modulation']}_ue{cfg['num_ue']}_r{cfg['rank']}_{stamp}"
    json_path = outdir / f"{stem}.json"
    json_path.write_text(json.dumps(campaign, indent=2))
    return json_path, save_campaign_plots(campaign, outdir, stem)


def main(argv: list[str] | None = None) -> int:
    """Entry point of ``python -m nr_ul_sim``; returns the process exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(join_signed_values(argv))
    if args.list:
        for plugin in args.ce_plugin:
            load_estimator_plugin(plugin)
        print(describe_options())
        return 0
    cfg = config_from_args(args)
    print("NR PUSCH uplink simulation")
    for key, value in cfg.summary().items():
        print(f"  {key}: {value}")
    json_path, plots = save_campaign(NRUplinkSimulator(cfg).run(), Path(args.outdir))
    print(f"\nWrote {json_path}")
    for png_path in plots:
        print(f"Wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
