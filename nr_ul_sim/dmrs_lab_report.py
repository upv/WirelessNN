"""Self-contained browser report and static figures for the DMRS laboratory."""
from __future__ import annotations

import json

import numpy as np


def write_report(outdir, manifest, views):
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
    payload = json.dumps({"cases": manifest["cases"], "rows": rows, "views": views},
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (outdir / "index.html").write_text(HTML.replace("__PAYLOAD__", payload), encoding="utf-8")


HTML = r'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UL DMRS laboratory</title>
<style>
body{font:16px system-ui;margin:0;background:#101827;color:#e5edf8}main{max-width:1400px;margin:auto;padding:28px}
h1{font-size:30px}h2{font-size:20px}p{line-height:1.55;color:#b9c9de}a{color:#7edbd0}
.controls,.cards{display:flex;gap:18px;flex-wrap:wrap;margin:20px 0}.card{background:#1b2940;padding:16px;border-radius:12px;flex:1;min-width:290px}
label{display:flex;flex-direction:column;gap:8px}select{max-width:94vw;background:#233650;color:white;padding:10px;border:1px solid #506683;border-radius:6px}
canvas{width:100%;height:auto;background:#111b2c}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:9px;text-align:right;border-bottom:1px solid #34445e}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}#meta{white-space:pre-wrap}input{width:240px}summary{cursor:pointer;color:#7edbd0}.hint{font-size:14px}
</style><main>
<h1>UL DMRS · лаборатория пилотов</h1>
<p>Один UE, один слой, DMRS Type 1 → LS на пилотах → частотная и временная интерполяция → LMMSE → LDPC.
Выберите сценарий и метод, затем перемещайте срезы по времени и частоте. Карты показывают первый слот и RX-антенну 0; статистика собрана по всем слотам и антеннам.</p>
<div class="controls"><label>Сценарий / SNR<select id="point"></select></label>
<label>Метод: частота / время<select id="method"></select></label>
<label>OFDM-символ <span id="symbolValue"></span><input id="symbol" type="range" min="0" max="13" value="7"></label>
<label>Поднесущая <span id="carrierValue"></span><input id="carrier" type="range" min="0" value="20"></label></div>
<p id="meta"></p>
<div class="cards"><section class="card"><h2>Ресурсная сетка</h2><canvas id="grid" width="540" height="220"></canvas><p class="hint">Синий: данные · серый: зарезервировано · бирюзовый: ненулевой DMRS. X: поднесущая, Y: OFDM-символ. Нажмите на карту для выбора срезов.</p></section>
<section class="card"><h2>Истинный |H|</h2><canvas id="truth" width="540" height="220"></canvas><p class="hint" id="scale"></p></section>
<section class="card"><h2>Оценённый |H|</h2><canvas id="estimate" width="540" height="220"></canvas></section>
<section class="card"><h2>|Ĥ − H|</h2><canvas id="error" width="540" height="220"></canvas><p class="hint" id="errorScale"></p></section></div>
<div class="cards"><section class="card"><h2>Срез по времени: Re(H)</h2><canvas id="timeCut" width="600" height="230"></canvas></section>
<section class="card"><h2>Срез по частоте: Re(H)</h2><canvas id="freqCut" width="600" height="230"></canvas></section></div>
<p class="hint">Бирюзовый: истинный канал · оранжевый: оценка · серые вертикали: координаты пилотов. Интерполяция применяется к комплексному H, не к его модулю. Все методы используют доступ ко всему слоту, включая будущие пилоты.</p>
<h2>Статистика выбранного сценария и SNR</h2><div class="scroll"><table><thead><tr><th>Частота / время</th><th>BER</th><th>BLER [95% CI]</th><th>Ошибок / TB</th><th>NMSE data</th><th>NMSE внутри</th><th>NMSE снаружи</th><th>Бит/слот</th><th>Мбит/с</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p class="hint">NMSE — отношение суммарных энергий, только на RE данных. «Внутри/снаружи» — относительно первого и последнего DMRS-символа.
Пустая область обозначена «—». Нулевой BLER означает отсутствие ошибок в данной выборке, а не доказанную безошибочность. Для выводов увеличьте --slots и повторите с другими --seed.</p>
<details><summary>Что делают методы и как читать результат</summary><p>
nearest — ближайший пилот; linear_hold — линейно между пилотами, постоянное значение за краями;
linear_extrapolate — продолжение крайней прямой; average — среднее по всем пилотам соответствующей оси.
При одном пилоте по оси все методы удерживают его значение. Экстраполяция усиливает шум и не обязана улучшать приём.
perfect — истинный канал в том же приёмнике, ориентир для сравнения, а не гарантия лучшего результата на малой выборке.
Все методы одного сценария сравниваются на одних и тех же битах, канале и шуме. Разные сетки DMRS не имеют попарно идентичных реализаций.
Полезная скорость учитывает размер TB и BLER; HARQ, MAC, управление мощностью, CFO и ICI не моделируются.
Дисперсия LS учитывает только тепловой шум, а не смещение от интерполяции. Результаты не являются сертификацией 3GPP.</p></details>
<p><a id="trace">Массивы выбранного слота (NPZ)</a> · <a href="metrics.csv">Все метрики (CSV)</a> · <a href="results.json">Конфигурации и версии (JSON)</a> · <a href="summary.png">Сводные графики</a></p>
<img src="summary.png" alt="BLER, NMSE и полезные биты на слот" style="width:100%;background:white">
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
$('scale').textContent=`Общая шкала |H|: 0 … ${num(max)} (тёмный → светлый)`;$('errorScale').textContent=`Шкала ошибки: 0 … ${num(emax)}`;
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
