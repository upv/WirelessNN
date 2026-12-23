"""Self-contained browser report and static figures for the DMRS laboratory.

Last stage of :mod:`nr_ul_sim.dmrs_lab`: it consumes the manifest (cases and
metrics rows) and the per-point browser views written by
:func:`nr_ul_sim.dmrs_lab.run_case` and produces

* ``summary.png``: BLER with its 95 % Wilson interval, data-RE NMSE and
  goodput (useful TB bits per slot) versus per-RE SNR, one curve per
  (case, method);
* ``index.html``: one offline file with the data embedded as JSON. It draws
  the resource grid, |H|, |Ĥ|, |Ĥ − H| for the first slot and RX antenna 0,
  time / frequency cuts of Re(H) and the metrics table.
"""
from __future__ import annotations

import json

import numpy as np


def write_report(outdir, manifest, views):
    """Write ``summary.png`` and ``index.html`` into ``outdir``.

    Args:
        outdir: existing output directory (``pathlib.Path``).
        manifest: dict with ``cases`` (per-case metadata) and ``rows`` (metrics).
        views: per (case, SNR) dicts with complex [T, F] slices packed as
            ``{"real", "imag"}`` lists, see :func:`nr_ul_sim.dmrs_lab.run_case`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = manifest["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for case in manifest["cases"]:
        cfg = case["config"]
        for method in dict.fromkeys(r["method"] for r in rows):
            rr = sorted((r for r in rows if r["case"] == case["case"] and r["method"] == method),
                        key=lambda r: r["snr_db"])
            x = [r["snr_db"] for r in rr]
            label = f"{case['case']} {method} ({cfg['speed_kmh']:g} km/h, add={cfg['dmrs_additional_position']})"
            # Asymmetric error bars from the Wilson bounds; NMSE values that
            # are missing (no data RE) or zero (perfect CSI) are not drawn on
            # the log axis.
            y = np.array([r["bler"] for r in rr])
            axes[0].errorbar(x, y, yerr=[np.maximum(0, y-[r["bler_ci_low"] for r in rr]),
                                       np.maximum(0, [r["bler_ci_high"] for r in rr]-y)],
                             marker=".", capsize=2, label=label)
            nmse = [r["nmse_data"] if r["nmse_data"] is not None and r["nmse_data"] > 0 else np.nan for r in rr]
            axes[1].semilogy(x, nmse, ".-")
            axes[2].plot(x, [r["goodput_bits_per_slot"] for r in rr], ".-")
    for ax, title in zip(axes, ("BLER + 95% Wilson interval", "Data-RE NMSE (linear ratio)", "Goodput (payload bits/slot)")):
        ax.set(title=title, xlabel="SNR per RE [dB]")
        ax.grid(True, alpha=.3)
    axes[0].set_ylim(-.03, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 0), ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "summary.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    # Data is embedded in a <script type="application/json"> element; escaping
    # "<" keeps a "</script>" inside any string from closing it early.
    payload = json.dumps({"cases": manifest["cases"], "rows": rows, "views": views},
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (outdir / "index.html").write_text(HTML.replace("__PAYLOAD__", payload), encoding="utf-8")


# Single-page viewer without external resources; write_report substitutes
# __PAYLOAD__ with the JSON data. The script recomputes |H| and |Ĥ − H| in the
# browser from the packed real/imaginary parts.
HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UL DMRS laboratory</title>
<style>
body{font:16px system-ui;margin:0;background:#101827;color:#e5edf8}main{max-width:1400px;margin:auto;padding:28px}
h1{font-size:30px}h2{font-size:20px}p{line-height:1.55;color:#b9c9de}a{color:#7edbd0}
.controls,.cards{display:flex;gap:18px;flex-wrap:wrap;margin:20px 0}.card{background:#1b2940;padding:16px;border-radius:12px;flex:1;min-width:290px}
label{display:flex;flex-direction:column;gap:8px}select{max-width:94vw;background:#233650;color:white;padding:10px;border:1px solid #506683;border-radius:6px}
canvas{width:100%;height:auto;background:#111b2c}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:9px;text-align:right;border-bottom:1px solid #34445e}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}#meta{white-space:pre-wrap}input{width:240px}summary{cursor:pointer;color:#7edbd0}.hint{font-size:14px}
</style><main>
<h1>UL DMRS · pilot laboratory</h1>
<p>One UE, one layer, DMRS Type 1 → pilot LS → frequency and time interpolation → LMMSE → LDPC.
Select a scenario and method, then move the time and frequency slices. Maps show the first slot and RX antenna 0; statistics cover all slots and antennas.</p>
<div class="controls"><label>Scenario / SNR<select id="point"></select></label>
<label>Method: frequency / time<select id="method"></select></label>
<label>OFDM symbol <span id="symbolValue"></span><input id="symbol" type="range" min="0" max="13" value="7"></label>
<label>Subcarrier <span id="carrierValue"></span><input id="carrier" type="range" min="0" value="20"></label></div>
<p id="meta"></p>
<div class="cards"><section class="card"><h2>Resource grid</h2><canvas id="grid" width="540" height="220"></canvas><p class="hint">Blue: data · gray: reserved · turquoise: nonzero DMRS. X: subcarrier, Y: OFDM symbol. Click the map to select slices.</p></section>
<section class="card"><h2>True |H|</h2><canvas id="truth" width="540" height="220"></canvas><p class="hint" id="scale"></p></section>
<section class="card"><h2>Estimated |H|</h2><canvas id="estimate" width="540" height="220"></canvas></section>
<section class="card"><h2>|Ĥ − H|</h2><canvas id="error" width="540" height="220"></canvas><p class="hint" id="errorScale"></p></section></div>
<div class="cards"><section class="card"><h2>Time slice: Re(H)</h2><canvas id="timeCut" width="600" height="230"></canvas></section>
<section class="card"><h2>Frequency slice: Re(H)</h2><canvas id="freqCut" width="600" height="230"></canvas></section></div>
<p class="hint">Turquoise: true channel · orange: estimate · gray vertical lines: pilot positions. Interpolation operates on complex H, not its magnitude. All methods can access the entire slot, including future pilots.</p>
<h2>Statistics for the selected scenario and SNR</h2><div class="scroll"><table><thead><tr><th>Frequency / time</th><th>BER</th><th>BLER [95% CI]</th><th>Errors / TB</th><th>NMSE data</th><th>NMSE interior</th><th>NMSE edges</th><th>Bits/slot</th><th>Mbps</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p class="hint">NMSE is the ratio of total energies on data REs only. Interior/edges refer to the interval between the first and last DMRS symbols.
An empty region is shown as “—”. Zero BLER means no errors in this sample, not proven error-free operation. For conclusions, increase --slots and repeat with different --seed values.</p>
<details><summary>How the methods work and how to interpret results</summary><p>
nearest — nearest pilot; linear_hold — linear between pilots, constant beyond the edges;
linear_extrapolate — extend the outermost secant; average — mean of all pilots along the corresponding axis.
With one pilot along an axis, every method holds its value constant. Extrapolation amplifies noise and need not improve reception.
perfect — the true channel in the same receiver, a comparison reference rather than a guarantee of better results on a small sample.
All methods within a scenario share the same bits, channel, and noise. Different DMRS grids do not have pairwise identical realizations.
Goodput accounts for TB size and BLER; HARQ, MAC, power control, CFO, and ICI are not modeled.
LS variance accounts for thermal noise only, not interpolation bias. Results do not constitute 3GPP certification.</p></details>
<p><a id="trace">Selected-slot arrays (NPZ)</a> · <a href="metrics.csv">All metrics (CSV)</a> · <a href="results.json">Configurations and versions (JSON)</a> · <a href="summary.png">Summary plots</a></p>
<img src="summary.png" alt="BLER, NMSE, and useful bits per slot" style="width:100%;background:white">
</main><script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
function option(select,text,value){let o=document.createElement('option');o.textContent=text;o.value=value;select.append(o)}
D.views.forEach((v,i)=>{const c=D.cases.find(c=>c.case===v.case).config;option($('point'),`${v.label} · add=${c.dmrs_additional_position} · ${c.speed_kmh} km/h · ${c.delay_spread_ns} ns`,i)});
const abs=z=>z.real.map((row,t)=>row.map((v,k)=>Math.hypot(v,z.imag[t][k])));
function heat(id,a,max,categorical=false){let c=$(id),ctx=c.getContext('2d'),h=a.length,w=a[0].length;ctx.clearRect(0,0,c.width,c.height);
for(let t=0;t<h;t++)for(let k=0;k<w;k++){const v=max>0?Math.min(1,a[t][k]/max):0;ctx.fillStyle=categorical?['#244568','#596576','#60e6cf'][a[t][k]]:`rgb(${Math.round(20+220*v)},${Math.round(35+160*v)},${Math.round(65+70*v)})`;ctx.fillRect(k*c.width/w,t*c.height/h,Math.ceil(c.width/w),Math.ceil(c.height/h))}
ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo((+$('carrier').value+.5)*c.width/w,0);ctx.lineTo((+$('carrier').value+.5)*c.width/w,c.height);ctx.moveTo(0,(+$('symbol').value+.5)*c.height/h);ctx.lineTo(c.width,(+$('symbol').value+.5)*c.height/h);ctx.stroke()}
function line(id,a,b,pilots,label){let c=$(id),ctx=c.getContext('2d'),lo=Math.min(...a,...b),hi=Math.max(...a,...b),pad=(hi-lo)*.1||.1;lo-=pad;hi+=pad;ctx.clearRect(0,0,c.width,c.height);
const x=i=>48+i*(c.width-64)/Math.max(1,a.length-1),y=v=>c.height-30-(v-lo)*(c.height-50)/(hi-lo);
ctx.strokeStyle='#506078';for(const p of pilots){ctx.beginPath();ctx.moveTo(x(p),20);ctx.lineTo(x(p),c.height-30);ctx.stroke()}
for(const [v,color] of [[a,'#60e6cf'],[b,'#ffb86b']]){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();v.forEach((z,i)=>i?ctx.lineTo(x(i),y(z)):ctx.moveTo(x(i),y(z)));ctx.stroke()}
ctx.fillStyle='#c9d6e8';ctx.font='12px system-ui';ctx.fillText(hi.toFixed(2),2,22);ctx.fillText(lo.toFixed(2),2,c.height-30);ctx.fillText(`0                       ${label} → ${a.length-1}`,48,c.height-7)}
function num(v){return v===null?'—':Number(v).toPrecision(3)}
function render(){const v=D.views[+$('point').value],name=$('method').value,e=v.estimates[name],c=D.cases.find(c=>c.case===v.case),t=+$('symbol').value,k=+$('carrier').value;
$('symbolValue').textContent=t;$('carrierValue').textContent=k;
$('meta').textContent=`DMRS: [${c.dmrs_symbols}] · mapping ${c.config.mapping_type} · length ${c.config.dmrs_length} · CDM groups ${c.config.num_cdm_groups_without_data} · reserved ${(100*c.reserved_fraction).toFixed(1)}% · TB ${c.tb_bits} bits · ${c.config.channel.toUpperCase()}`;
const a=abs(v.truth),b=abs(e),err=e.real.map((r,t)=>r.map((x,k)=>Math.hypot(x-v.truth.real[t][k],e.imag[t][k]-v.truth.imag[t][k])));
const max=Math.max(...a.flat(),...b.flat()),emax=Math.max(...err.flat());heat('grid',v.grid,2,true);heat('truth',a,max);heat('estimate',b,max);heat('error',err,emax);
$('scale').textContent=`Shared |H| scale: 0 … ${num(max)} (dark → light)`;$('errorScale').textContent=`Error scale: 0 … ${num(emax)}`;
line('timeCut',v.truth.real.map(r=>r[k]),e.real.map(r=>r[k]),c.dmrs_symbols,'OFDM symbol');
const carriers=v.grid[c.dmrs_symbols[0]].map((g,k)=>g===2?k:-1).filter(k=>k>=0);
line('freqCut',v.truth.real[t],e.real[t],carriers,'subcarrier');$('trace').href=v.trace;
$('metrics').replaceChildren();for(const r of D.rows.filter(r=>r.case===v.case&&r.snr_db===v.snr_db)){let tr=document.createElement('tr');if(r.method===name)tr.style.background='#294259';
for(const s of [r.method,num(r.ber),`${num(r.bler)} [${num(r.bler_ci_low)}, ${num(r.bler_ci_high)}]`,`${r.block_errors}/${r.num_blocks}`,num(r.nmse_data),num(r.nmse_interior),num(r.nmse_edges),num(r.goodput_bits_per_slot),num(r.goodput_mbps)]){let td=document.createElement('td');td.textContent=s;tr.append(td)}$('metrics').append(tr)}}
function point(){const v=D.views[+$('point').value],old=$('method').value;$('method').replaceChildren();Object.keys(v.estimates).forEach(n=>option($('method'),n,n));if(v.estimates[old])$('method').value=old;
$('carrier').max=v.grid[0].length-1;$('symbol').max=v.grid.length-1;render()}
$('point').onchange=point;for(const id of ['method','symbol','carrier'])$(id).oninput=render;
for(const id of ['grid','truth','estimate','error'])$(id).onclick=event=>{const rect=$(id).getBoundingClientRect();$('carrier').value=Math.floor((event.clientX-rect.left)/rect.width*(+$('carrier').max+1));$('symbol').value=Math.floor((event.clientY-rect.top)/rect.height*(+$('symbol').max+1));render()};point();
</script></html>'''
