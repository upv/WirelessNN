"""Standalone English HTML report and CSV exports.

:func:`report` is called after every finished search and at the end of each
stage. It rebuilds, from results/*.json and model_status.json:

* ``working_points.csv``: one line per finished row with status, WP and the
  confidence bracket [wp_lower_db, wp_upper_db];
* ``csi_penalty.csv``: paired CSI penalty WP(ls_lin) − WP(perfect) in dB for
  every (channel, modulation) where both searches are ``measured``. Both rows
  replay the same saved channel with the same per-SNR random streams;
* ``summary.png`` and ``report.html`` (the figure is embedded as base64, so the
  page is self-contained): WP versus measured RMS delay spread, histogram of
  the CSI penalty, BLER curves with intervals for the first channel, model
  selection tables and the list of failed jobs.
"""
from collections import Counter
import csv
import html
import io
import base64
from pathlib import Path

from .core import read_json, plan
from .models import records


def report(root, cfg):
    """Write the CSV exports, summary.png and report.html; returns the report path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    rows = records(root)
    status = Counter(r["status"] for r in rows)
    failures = list((root/"failures").glob("*.json"))
    fields = ["id", "channel_id", "channel", "scenario", "modulation", "estimator", "status", "wp_snr_db"]
    with open(root/"working_points.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields+["wp_lower_db", "wp_upper_db"])
        for r in rows:
            writer.writerow([r.get(k) for k in fields]+r["wp_interval_db"])
    # Pair the perfect-CSI and LS-CSI results of the same channel and modulation.
    pairs = {}
    for r in rows:
        pairs.setdefault((r["channel_id"], r["modulation"]), {})[r["estimator"]] = r
    deltas = []
    for key, pair in pairs.items():
        if all(e in pair and pair[e]["status"] == "measured" for e in ("perfect", "ls_lin")):
            deltas.append((*key, pair["ls_lin"]["wp_snr_db"]-pair["perfect"]["wp_snr_db"]))
    with open(root/"csi_penalty.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["channel_id", "modulation", "ls_minus_perfect_wp_db"])
        writer.writerows(deltas)
    models = read_json(root/"model_status.json") if (root/"model_status.json").exists() else {}
    colors = {"perfect": "tab:blue", "ls_lin": "tab:orange", "ls_nn": "tab:green"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), layout="constrained")
    for est in cfg["estimators"]:
        selected = [r for r in rows if r["estimator"] == est and r["status"] == "measured"]
        axes[0].scatter([r["features"]["rms_delay_ns_mean"] for r in selected], [r["wp_snr_db"] for r in selected], label=est, alpha=.7, color=colors.get(est))
    axes[0].set(xlabel="Measured RMS delay spread [ns]", ylabel="BLER working point [dB]", title="Qualified measurements only")
    axes[0].legend()
    if not any(r["status"] == "measured" for r in rows):
        axes[0].text(.5, .5, "No qualified WP measurements yet", ha="center", transform=axes[0].transAxes)
    if not deltas:
        axes[1].text(.5, .5, "No qualified CSI pairs yet", ha="center", transform=axes[1].transAxes)
    if deltas:
        axes[1].hist([r[2] for r in deltas], bins=min(15, len(deltas)))
    axes[1].set(xlabel="LS WP − perfect CSI WP [dB]", ylabel="Paired channels", title="Practical CSI penalty")
    # Third panel: BLER versus SNR of every estimator on the first channel and
    # modulation; the x range is zoomed around the probed segments that cross the target.
    window = []
    if rows:
        first = rows[0]
        for r in rows:
            if (r["channel_id"], r["modulation"]) == (first["channel_id"], first["modulation"]):
                p = r["points"]
                axes[2].plot([v["snr_db"] for v in p], [v["bler"] for v in p], "o-", label=r["estimator"], color=colors.get(r["estimator"]))
                axes[2].fill_between([v["snr_db"] for v in p], [v["interval"][0] for v in p], [v["interval"][1] for v in p], alpha=.15, color=colors.get(r["estimator"]))
                for a, b in zip(p, p[1:]):
                    if a["bler"] >= cfg["target_bler"] >= b["bler"]:
                        window.extend([a["snr_db"], b["snr_db"]])
        axes[2].legend()
    if window:
        axes[2].set_xlim(min(window)-2, max(window)+2)
    axes[2].axhline(cfg["target_bler"], color="gray", linestyle="--")
    axes[2].set(xlabel="SNR [dB]", ylabel="Transport-block BLER", title="First channel: measured BLER", ylim=(0, 1))
    fig.savefig(root/"summary.png", dpi=140)
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=140)
    plt.close(fig)
    image = base64.b64encode(stream.getvalue()).decode()
    def escape(value):
        return html.escape(str(value))
    content = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Working point study</title>",
               "<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}img{max-width:100%}pre{white-space:pre-wrap}</style>",
               "<h1>Frozen-channel uplink working point study</h1>",
               f"<p>Completed searches: {len(rows)} / {len(plan(cfg))} planned. Failed jobs: {len(failures)}. Status counts: {escape(dict(status))}.</p>",
               f"<p>Target: {100*cfg['target_bler']:g}% pooled transport-block BLER; equal blocks per UE. LMMSE, per-UE unit transmit power, no other-cell interference.</p>",
               "<p>Each search repeats one saved slot channel with fresh bits and noise. This is a conditional WP, not an ensemble fading-average WP. SNR is per-UE received reference power per antenna/resource element. Path loss is normalized out. RT uses its specified scene; an empty scene is LOS only.</p>",
               "<p>Intervals use simultaneous approximate Wilson bounds per UE and assume monotone BLER. Unresolved, censored and nonmonotone results are retained but excluded from regression. Hardware/library versions can change bitwise results; saved channels preserve the physical input.</p>",
               f"<img alt='Working points and CSI penalty' src='data:image/png;base64,{image}'>",
               "<h2>Model selection</h2><p>Models are selected by grouped cross-validation on training channels; all MCS variants of a channel stay together. The holdout is fixed by channel ID. Repeated incremental evaluation is exploratory. Small-sample performance is provisional.</p>"]
    for est, result in models.items():
        content.append(f"<h3>{escape(est)}</h3><p>Status: {escape(result['status'])}; samples: {result.get('samples', 0)}</p>")
        if result["status"] == "trained":
            current_count = sum(r["status"] == "measured" and r["estimator"] == est for r in rows)
            content.append(f"<p>Selected: {escape(result['selected_model'])}. Holdout MAE {result['test_mae_db']:.3f} dB; RMSE {result['test_rmse_db']:.3f} dB. Training/test channel groups: {result['train_groups']}/{result['test_groups']}. Model uses {result['samples']} of {current_count} currently qualified rows.</p>")
            content.append("<table><tr><th>Candidate</th><th>CV MAE [dB]</th><th>Fold SD [dB]</th></tr>")
            for name, score in result["cv"].items():
                content.append(f"<tr><td>{escape(name)}</td><td>{score['mae_db']:.3f}</td><td>{score['std_db']:.3f}</td></tr>")
            content.append("</table>")
            weights = result.get("standardized_coefficients", result.get("impurity_importances", {}))
            if weights:
                content.append("<h4>Model terms / associations</h4><p>Standardized Ridge coefficients or tree impurity importances; not causal effects.</p><table><tr><th>Feature</th><th>Value</th></tr>")
                for name, value in sorted(weights.items(), key=lambda item: -abs(item[1]))[:12]:
                    content.append(f"<tr><td>{escape(name)}</td><td>{value:.4g}</td></tr>")
                content.append("</table>")
    content.append("<h2>Measurements</h2><p>Full counts and every tested SNR are in results/*.json and probes/*.json. Export: working_points.csv; paired CSI differences: csi_penalty.csv.</p><table><tr>"+"".join(f"<th>{escape(k)}</th>" for k in fields+["WP interval [dB]"])+"</tr>")
    for r in rows:
        content.append("<tr>"+"".join(f"<td>{escape(r.get(k))}</td>" for k in fields)+f"<td>{escape(r['wp_interval_db'])}</td></tr>")
    content.append("</table><h2>Failed jobs</h2>")
    for p in failures:
        content.append(f"<pre>{escape(read_json(p))}</pre>")
    content.append("</html>")
    (root/"report.html").write_text("\n".join(content))
    return root/"report.html"
