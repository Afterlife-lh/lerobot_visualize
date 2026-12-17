"""Create an offline, self-contained page from audited model diagnostics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/lh/.cache/huggingface/lerobot/stapler/press_the_stapler_paper_show')


def main() -> None:
    output=ROOT/'presentation/model_diagnostics'
    metadata=json.loads((output/'metadata.json').read_text(encoding='utf-8'))
    arrays=np.load(output/'model_diagnostics.npz',allow_pickle=False)
    valid=arrays['diagnostic_valid'].astype(bool)
    full=arrays['attention_full']
    assert full.shape==(323,50,300)
    # Five action queries averaged per row; five history tokens summed per bin.
    query=full.reshape(323,10,5,3,20,5).mean(axis=2).sum(axis=-1).reshape(323,10,60)
    query_valid=arrays['effective_valid'].transpose(0,2,1).reshape(323,3,20,5).any(-1).reshape(323,60)
    np.testing.assert_allclose(query[valid].sum(-1),1,atol=1e-5)
    force=json.loads((ROOT/'presentation/force_show.json').read_text(encoding='utf-8'))
    payload={
        'meta':metadata,'frames':list(range(323)),'valid':valid.tolist(),
        'betaLatest':arrays['beta_latest'].tolist(),'betaMean':arrays['beta_window_mean'].tolist(),
        'mass':arrays['attention_mass'].tolist(),'history':arrays['attention_history'].tolist(),
        'tokenValid':arrays['effective_valid'].transpose(0,2,1).tolist(),
        'ages':arrays['relative_time_s'].tolist(),'query':query.tolist(),'queryValid':query_valid.tolist(),
        'fy':[row['force_tool_N'][1] if row['force_tool_N'] is not None else None for row in force['frames']],
    }
    with (output/'beta_attention_curves.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['frame_index','time_s','valid','beta_I_latest','beta_R_latest','beta_F_latest','beta_I_mean','beta_R_mean','beta_F_mean','attention_I','attention_R','attention_F'])
        for i in range(323):
            row=[i,i/30,int(valid[i])]
            row.extend(arrays['beta_latest'][i].tolist()+arrays['beta_window_mean'][i].tolist()+arrays['attention_mass'][i].tolist() if valid[i] else ['']*9)
            writer.writerow(row)
    chart=(Path(__file__).resolve().parents[1]/'static/vendor/chart.umd.min.js').read_text(encoding='utf-8')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>订书机 Ep 2 · V3 β与注意力</title>
<style>body{margin:0;background:#f1f5f9;color:#24364a;font:15px system-ui,"Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:25px}h1{font-size:26px}h2{font-size:18px;margin:0 0 12px}p{line-height:1.7}.card{padding:20px;margin:18px 0;background:white;border:1px solid #d9e3ee;border-radius:12px}.chart{height:260px}.heat{display:block;width:100%;height:420px}.query{display:block;width:100%;height:280px}.controls{position:sticky;top:0;padding:12px;background:#e8f0f8;z-index:10;border-radius:8px}input[type=range]{width:60%;vertical-align:middle}button,select{padding:5px 9px;border:1px solid #bbc9d7;border-radius:6px;background:white}button{cursor:pointer;float:right}.note{font-size:13px;color:#566d83}.row{display:flex;gap:18px;flex-wrap:wrap}code{overflow-wrap:anywhere}#readout{font-family:ui-monospace,monospace}</style>
<main><h1>订书机 Ep 2：V3 β 与物理历史注意力</h1><p>同一份展示数据集 <code>stapler/press_the_stapler_paper_show / Ep 0</code>，323帧。使用订书机任务最终权重 checkpoint 29999 离线重放，全部动作预测仅记录。</p>
<p class="note">I=滤波电流，R=电流残差，F=名义末端力。模型输入保留原始物理信息，未使用Fy展示修订。β是可靠性先验，注意力是特征分配，不等同于因果贡献。</p>
<div class="controls"><input id="frame" type="range" min="0" max="322" value="0"><span id="label"></span><div id="readout"></div></div>
<section class="card"><button data-chart="fy">保存PNG</button><h2>末端坐标系 Fy（展示修订）</h2><div class="chart"><canvas id="fy"></canvas></div></section>
<section class="card"><button data-chart="beta">保存PNG</button><h2>βᴵ / βᴿ / βᶠ <select id="beta-mode"><option value="latest">最近有效历史时刻</option><option value="mean">历史窗口均值</option></select></h2><div class="chart"><canvas id="beta"></canvas></div></section>
<section class="card"><button data-chart="mass">保存PNG</button><h2>三支路注意力质量随轨迹变化</h2><div class="chart"><canvas id="mass"></canvas></div><p class="note">对4个注意力头、10次去噪与50个动作query取均值，再对各支路100个历史token求和；有可用物理记忆时三者之和为1。</p></section>
<section class="card"><button data-canvas="history">保存PNG</button><h2>历史注意力热力图：I / R / F <select id="heat-scale"><option value="log">对数增强色标</option><option value="linear">线性色标</option></select></h2><canvas id="history" class="heat"></canvas><p class="note">横轴=轨迹帧；每个面板的纵轴=100Hz历史槽，从约1秒前到最近可用。三个面板使用同一色标，灰色表示无效token。对数增强仅改变颜色映射，原始权重保持不变。</p><p id="hover" class="note"></p></section>
<section class="card"><button data-canvas="query">保存PNG</button><h2>当前帧：未来动作query × 物理历史token</h2><canvas id="query" class="query"></canvas><p class="note">随上方帧滑块变化。每行对5个动作query取均值，每列对5个历史token权重求和；I/R/F各20列。所有帧共用同一色标，完整50×300矩阵保存在NPZ中。</p></section>
<section class="card"><h2>来源与口径</h2><p id="source" class="note"></p><p class="note">前两帧缺少可用物理历史，曲线留空。当前力估计无效后，历史窗中仍有效的力token可能继续获得注意力。模型参数、冻结归一化、输入校验和及采样设置见同目录metadata.json。</p></section></main>
<script>__CHART__</script><script>
const d=__DATA__, colors=['#e34a33','#25826e','#386bb0'], labels=['I 滤波电流','R 电流残差','F 名义末端力'];let current=0, heatScale='log';
const cursor={id:'cursor',afterDatasetsDraw(c){const ctx=c.ctx,x=c.scales.x.getPixelForValue(current);ctx.save();ctx.strokeStyle='#a72833';ctx.beginPath();ctx.moveTo(x,c.chartArea.top);ctx.lineTo(x,c.chartArea.bottom);ctx.stroke();ctx.restore()}};
function opts(unit,bounded){return{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},plugins:{legend:{position:'bottom'},tooltip:{callbacks:{title:a=>'帧 '+a[0].label+' / '+(Number(a[0].label)/30).toFixed(3)+' s'}}},scales:{x:{type:'linear',min:0,max:322,title:{display:true,text:'轨迹帧'}},y:{title:{display:true,text:unit},...(bounded?{min:0,max:1}:{})}},onClick:(e,items,c)=>setFrame(Math.round(c.scales.x.getValueForPixel(e.x)))}}
function lines(values,prefix){return[0,1,2].map(j=>({label:prefix+labels[j],data:d.frames.map((x,i)=>({x,y:d.valid[i]?values[i][j]:null})),borderColor:colors[j],borderWidth:1.8,pointRadius:0,spanGaps:false}))}
const charts={fy:new Chart(document.getElementById('fy'),{type:'line',data:{datasets:[{label:'Fy（展示修订，名义N）',data:d.fy.map((y,x)=>({x,y})),borderColor:'#25826e',pointRadius:0,borderWidth:1.8,spanGaps:false}]},options:opts('Fy / N',false),plugins:[cursor]}),beta:new Chart(document.getElementById('beta'),{type:'line',data:{datasets:lines(d.betaLatest,'β ')},options:opts('可靠性先验',true),plugins:[cursor]}),mass:new Chart(document.getElementById('mass'),{type:'line',data:{datasets:lines(d.mass,'Attention ')},options:opts('注意力质量',true),plugins:[cursor]})};
document.getElementById('beta-mode').onchange=e=>{charts.beta.data.datasets=lines(e.target.value==='mean'?d.betaMean:d.betaLatest,'β ');charts.beta.update('none')};
function color(v,max){const stops=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],f=Math.max(0,Math.min(1,v/Math.max(max,1e-12))),z=(heatScale==='log'?Math.log1p(1000*f)/Math.log1p(1000):f)*4,i=Math.min(3,Math.floor(z)),t=z-i;return'rgb('+stops[i].map((a,j)=>Math.round(a+t*(stops[i+1][j]-a))).join(',')+')'}
let historyBase=null,hg=null;let maxHistory=0,maxQuery=0;for(const frame of d.history)for(const branch of frame)for(const value of branch)maxHistory=Math.max(maxHistory,value);for(const frame of d.query)for(const row of frame)for(const value of row)maxQuery=Math.max(maxQuery,value);
function scale(ctx,x,y,max){for(let i=0;i<150;i++){const f=i/149,v=heatScale==='log'?Math.expm1(f*Math.log1p(1000))/1000:f;ctx.fillStyle=color(v*max,max);ctx.fillRect(x+i,y,1,9)}ctx.fillStyle='#354457';ctx.fillText('0 → '+max.toPrecision(3)+'（固定'+(heatScale==='log'?'对数':'线性')+'色标）',x+160,y+9)}
function drawHistory(){const c=document.getElementById('history');c.width=Math.max(300,c.clientWidth);c.height=420;const base=document.createElement('canvas');base.width=c.width;base.height=c.height;const ctx=base.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);ctx.font='11px sans-serif';const left=110,width=c.width-left-15,ph=113,hh=96;for(let b=0;b<3;b++){const top=25+b*ph;ctx.fillStyle='#354457';ctx.fillText(labels[b],0,top+14);ctx.fillText('约1秒前',25,top+33);ctx.fillText('最近可用',25,top+hh-3);for(let i=0;i<323;i++)for(let t=0;t<100;t++){ctx.fillStyle=d.tokenValid[i][b][t]?color(d.history[i][b][t],maxHistory):'#e1e5e9';ctx.fillRect(left+i/323*width,top+t/100*hh,width/323+.5,hh/100+.5)}}ctx.fillStyle='#354457';ctx.fillText('轨迹帧0',left,380);ctx.fillText('轨迹帧322',c.width-85,380);scale(ctx,left,397,maxHistory);historyBase=base;hg={left,width,ph,hh};drawHistoryCursor()}
function drawHistoryCursor(){if(!historyBase)return;const c=document.getElementById('history'),ctx=c.getContext('2d');ctx.drawImage(historyBase,0,0);const x=hg.left+(current+.5)/323*hg.width;ctx.strokeStyle='#d73027';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(x,20);ctx.lineTo(x,360);ctx.stroke();ctx.fillStyle='#9c2332';ctx.fillText('当前帧 '+current,hg.left,13)}
function drawQuery(){const c=document.getElementById('query');c.width=Math.max(300,c.clientWidth);c.height=280;const ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);ctx.font='11px sans-serif';const left=95,width=c.width-left-15,top=40,height=190;for(let q=0;q<10;q++){ctx.fillStyle='#354457';ctx.fillText('query '+q*5+'–'+(q*5+4),0,top+(q+.65)/10*height);for(let k=0;k<60;k++){ctx.fillStyle=d.queryValid[current][k]?color(d.query[current][q][k],maxQuery):'#e1e5e9';ctx.fillRect(left+k/60*width,top+q/10*height,width/60+.5,height/10+.5)}}ctx.fillStyle='#354457';labels.forEach((s,b)=>ctx.fillText(s+'：旧 → 新',left+(b+.12)/3*width,25));scale(ctx,left,255,maxQuery)}
function setFrame(index){current=Math.max(0,Math.min(322,index));document.getElementById('frame').value=current;document.getElementById('label').textContent='帧 '+current+' / '+(current/30).toFixed(3)+'s';document.getElementById('readout').textContent=d.valid[current]?'β最近时刻：'+d.betaLatest[current].map(v=>v.toFixed(4)).join(' / ')+'　注意力：'+d.mass[current].map(v=>v.toFixed(4)).join(' / '):'物理历史尚不可用';Object.values(charts).forEach(c=>c.draw());drawHistoryCursor();drawQuery()}
document.getElementById('frame').oninput=e=>setFrame(Number(e.target.value));document.getElementById('history').onclick=e=>{const c=e.currentTarget,r=c.getBoundingClientRect();setFrame(Math.floor(((e.clientX-r.left)*c.width/r.width-hg.left)/hg.width*323))};document.getElementById('history').onmousemove=e=>{const c=e.currentTarget,r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,y=(e.clientY-r.top)*c.height/r.height,i=Math.floor((x-hg.left)/hg.width*323),b=Math.floor((y-25)/hg.ph),t=Math.floor(((y-25)-b*hg.ph)/hg.hh*100);if(i>=0&&i<323&&b>=0&&b<3&&t>=0&&t<100)document.getElementById('hover').textContent='帧 '+i+' / '+labels[b]+' / 历史 '+(d.ages[i][t]*1000).toFixed(1)+'ms / '+(d.tokenValid[i][b][t]?d.history[i][b][t].toPrecision(5):'无效token')};
for(const button of document.querySelectorAll('button[data-chart],button[data-canvas]'))button.onclick=()=>{const c=button.dataset.chart?charts[button.dataset.chart].canvas:document.getElementById(button.dataset.canvas),a=document.createElement('a');a.download='V3_'+(button.dataset.chart||button.dataset.canvas)+'_real_model_diagnostics.png';a.href=c.toDataURL();a.click()};
document.getElementById('source').textContent='checkpoint：'+d.meta.checkpoint+'；固定初始噪声seed='+d.meta.seed+'；gamma='+d.meta.gamma.toFixed(6)+'。附加诊断计算图与原生BF16采样的归一化最大差异='+d.meta.ordinary_sampler_comparison.max_normalized_difference.toPrecision(4)+'，完整数值比较已记录。';
document.getElementById('heat-scale').onchange=e=>{heatScale=e.target.value;drawHistory();drawQuery()};
window.addEventListener('resize',()=>{drawHistory();drawQuery()});drawHistory();setFrame(150);
</script></html>'''
    html=html.replace('__CHART__',chart.replace('</script','<\\/script')).replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False))
    (output/'beta_attention_demo.html').write_text(html,encoding='utf-8')
    (output/'plot_data.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('DIAGNOSTICS_PAGE_CREATED',str(output/'beta_attention_demo.html'),flush=True)


if __name__ == '__main__':
    main()
