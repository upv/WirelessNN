"""Write portable metric tables and figures; no simulation or device access.

Output side of ``evaluation``: bler.csv / nmse.csv, one BLER and one NMSE
plot per (channel family, modulation) with a curve per estimator and UE,
and REPORT.md describing how the metrics were counted.
"""

import csv

ESTIMATORS = ("perfect", "ls_lin", "model")
NMSE_DISPLAY_FLOOR_DB = -120.0


def write_csv(path, rows):
    """Preserve the public column names and row order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_curve(rows, family, modulation, estimator, ue):
    """Select one plotted curve without changing the saved metric values."""
    selected = [
        row
        for row in rows
        if row["channel"] == family
        and row["modulation"] == modulation
        and row["estimator"] == estimator
        and row["ue"] == ue
    ]
    return sorted(selected, key=lambda row: row["snr_db"])


def plot_metric(output, rows, family, modulation, metric):
    """Render one family/modulation; NMSE flooring is strictly display-only.

    Writes output/<metric>_<family>_<modulation>.png. NMSE values below
    -120 dB, and the null dB value of perfect CSI (zero error), are drawn
    at the -120 dB floor.
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for estimator in ESTIMATORS:
        for ue in range(2):
            curve = select_curve(rows, family, modulation, estimator, ue)
            if not curve:
                continue
            snrs = [row["snr_db"] for row in curve]
            if metric == "bler":
                values = [row["bler"] for row in curve]
                axis.plot(snrs, values, marker="o", label=f"{estimator} UE{ue}")
            else:
                values = [
                    (
                        max(NMSE_DISPLAY_FLOOR_DB, row["nmse_db"])
                        if row["nmse_db"] is not None
                        else NMSE_DISPLAY_FLOOR_DB
                    )
                    for row in curve
                ]
                axis.plot(
                    snrs,
                    values,
                    marker="o",
                    linestyle="--" if ue else "-",
                    label=f"{estimator} UE{ue}",
                )

    axis.set_xlabel("SNR (dB), per-UE transmit power normalization")
    if metric == "bler":
        axis.axhline(0.1, color="gray", linestyle=":")
        axis.set(
            ylabel="Transport-block error rate",
            ylim=(-0.02, 1.02),
            title=f"{family} / {modulation}",
        )
    else:
        axis.set(
            ylabel="NMSE (dB)",
            title=f"{family} / {modulation}\nDisplay floor: -120 dB; perfect CSI has zero error",
        )
        axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / f"{metric}_{family}_{modulation}.png")
    plt.close(figure)


def write_report(output, metrics, nmse_metrics, evaluated_shards):
    """Save all report files before any interactive plot presentation."""
    write_csv(output / "bler.csv", metrics)
    write_csv(output / "nmse.csv", nmse_metrics)
    cases = sorted({(row["channel"], row["modulation"]) for row in metrics})
    for family, modulation in cases:
        plot_metric(output, metrics, family, modulation, "bler")
        plot_metric(output, nmse_metrics, family, modulation, "nmse")

    (output / "REPORT.md").write_text(
        "# Held-out BLER and NMSE evaluation\n\n"
        f"Decoded {evaluated_shards} saved shards, using identical slots for perfect CSI, linear LS and model.\n\n"
        "See bler.csv and bler.json for per-UE transport-block errors and Wilson intervals. "
        "See nmse.csv, nmse.json and nmse_*.png for every estimator's per-UE channel NMSE. "
        "NMSE is total squared error divided by total reference energy across slots, RX ports, layers "
        "and all occupied resource elements, including pilots. Perfect CSI has exactly zero NMSE; "
        "its dB value is negative infinity (null in JSON, blank in CSV). "
        "NMSE plots clip values below -120 dB for display only.\n\n"
        "Model decoding assumes zero CSI error variance; the BCE equalizer uses thermal noise only. "
        "This is an initial receiver baseline, not a calibrated uncertainty model. "
        "Small smoke runs validate execution, not BLER accuracy. Intervals describe slot trials; "
        "they do not quantify uncertainty across channel populations.\n"
    )
    print(f"Report: {output / 'REPORT.md'}", flush=True)
