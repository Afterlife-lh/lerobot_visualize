// The shared batch plan owns frame trimming; this panel only proposes/reviews labels.
let plugPlan = null;
let plugOverrides = {};
let plugFrame = 0;
let plugEpisode = null;
let plugDraftDirty = false;
let plugSourcePath = '';

function plugHasDraft() { return plugDraftDirty; }
function plugCanSwitchEpisode(episode) {
    if (plugDraftDirty && episode !== plugEpisode) {
        $('episode-select').value=String(plugEpisode);
        status('本段边界尚未应用，请先应用修订或恢复自动结果。','warning');
        return false;
    }
    return true;
}

function plugLabelPayload() {
    const source=$('input-path').value.trim();
    if (source!==plugSourcePath) {
        plugSourcePath=source;plugPlan=null;plugOverrides={};plugEpisode=null;plugDraftDirty=false;
    }
    return {plug_labels_overrides: JSON.parse(JSON.stringify(plugOverrides)),
        plug_labels_preview_token: plugPlan?.preview_token || null};
}

function renderPlugLabels(labels) {
    plugPlan = labels || null;
    const panel = $('plug-labels-report');
    panel.style.display = labels ? 'block' : 'none';
    if (!labels) { plugDraftDirty=false;plugEpisode=null;$('plug-review').style.display='none'; return; }
    panel.className = `force-quality ${labels.unresolved_episodes ? 'warning' : ''}`;
    const rows = labels.episodes.map(row=>`<tr>
        <td><button type="button" class="secondary" data-plug-episode="${row.input_episode_index}">Ep ${row.input_episode_index}</button></td>
        <td>${row.start_frame ?? '—'} → ${row.release_frame ?? '—'}</td>
        <td>${row.positive_frames} / ${row.zero_frames}</td>
        <td>${row.status==='all_zero'?'显式全0':row.status==='unresolved'?'边界未决':row.confirmed?'已视频确认':row.status==='manual'?'手动边界':'自动生成'}${row.candidates.length>1?' · 多候选':''}</td>
        <td>${esc(row.reason || '')}</td></tr>`).join('');
    panel.innerHTML=`<b>插头对准插入阶段标签</b>
        <p>insertion_phase：[1] float32。绿色=1（对准/插入过程），灰色=0。输出1共 ${labels.positive_frames} 帧，0共 ${labels.zero_frames} 帧；未决 ${labels.unresolved_episodes} 段。</p>
        <p>从停顿中位帧到松爪帧，均含端点。自动松爪判据：相对停顿夹爪宽度持续至少0.1秒增大5mm，取首次跨越帧；可按画面修订。
        ${labels.preserves_dual_rate?'已自动启用高频侧录同步保存。':''}${labels.replaces_existing_field?'已有 insertion_phase 将重新生成。':''}</p>
        <div class="quality-scroll"><table><thead><tr><th>输入片段</th><th>1区间（原输入帧）</th><th>输出1 / 0帧数</th><th>状态</th><th>原因</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p>点击片段查看同步视频和标签色带。未决片段必须修订或显式设为全0；已有 success 字段与本标签独立。</p>`;
    panel.querySelectorAll('[data-plug-episode]').forEach(button=>button.onclick=()=>{
        $('episode-select').value=button.dataset.plugEpisode; renderSelectedEpisode();
    });
}

function plugTimelineSvg(row, frame) {
    const max=Math.max(1,row.input_frame_count-1),x=v=>20+Math.max(0,Math.min(max,v))/max*700;
    const positive=!row.all_zero && row.status!=='unresolved' && row.start_frame!=null && row.release_frame!=null;
    const left=positive?x(row.start_frame-.5):0, right=positive?x(row.release_frame+.5):0;
    return `<svg viewBox="0 0 740 74" aria-label="标签时间轴：绿色1，灰色0">
        <rect x="20" y="16" width="700" height="24" fill="#e2e8f0"/>
        ${positive?`<rect x="${left}" y="16" width="${Math.max(1,right-left)}" height="24" fill="#86efac"/>`:''}
        ${(row.candidates||[]).map(c=>`<rect x="${x(c.start_frame)}" y="44" width="${Math.max(2,x(c.end_frame+1)-x(c.start_frame))}" height="5" fill="${c.id===row.selected_candidate_id?'#2563eb':'#93c5fd'}"/>`).join('')}
        ${row.keep_start>0?`<rect x="20" y="16" width="${x(row.keep_start)-20}" height="24" fill="#fecaca" opacity="0.8"/>`:''}
        ${row.keep_end<max?`<rect x="${x(row.keep_end+1)}" y="16" width="${720-x(row.keep_end+1)}" height="24" fill="#fecaca" opacity="0.8"/>`:''}
        <line x1="${x(frame)}" y1="10" x2="${x(frame)}" y2="50" stroke="#dc2626" stroke-width="2"/>
        <text x="20" y="66" font-size="11">帧0</text><text x="620" y="66" font-size="11">帧${max}</text>
        ${positive?`<text x="${x(row.start_frame)}" y="12" font-size="10">1起点 ${row.start_frame}</text><text x="${x(row.release_frame)}" y="58" font-size="10" text-anchor="end">松爪 ${row.release_frame}</text>`:''}
        </svg>`;
}

function plugLabelAt(row, frame) {
    if (row.status==='unresolved') return null;
    return !row.all_zero && frame>=row.start_frame && frame<=row.release_frame ? 1 : 0;
}

function showPlugFrame(row, index, seek=false) {
    if (!plugPlan?.episodes.includes(row)) return;
    plugFrame=Math.max(0,Math.min(row.input_frame_count-1,Math.floor(index)));
    const label=plugLabelAt(row,plugFrame), current=$('plug-current');
    current.className=`plug-current ${label===1?'positive':''}`;
    const kept=plugFrame>=row.keep_start && plugFrame<=row.keep_end;
    current.textContent=`输入帧 ${plugFrame} / ${(plugFrame/plugPlan.fps).toFixed(3)}s · insertion_phase=${label==null?'未决':label}${kept?'':' · 此帧将被裁剪'}`;
    $('plug-slider').value=plugFrame;
    $('plug-timeline').innerHTML=plugTimelineSvg(row,plugFrame);
    if (seek) document.querySelectorAll('#plug-review video').forEach(v=>{v.currentTime=plugFrame/plugPlan.fps;});
}

function renderPlugEpisode(episode) {
    const panel=$('plug-review'),row=plugPlan?.episodes.find(r=>r.input_episode_index===episode);
    if (!row) { panel.style.display='none'; return; }
    const same=plugEpisode===episode;
    plugDraftDirty=false;
    plugEpisode=episode;
    if (!same) plugFrame=Math.max(0,(row.start_frame??0)-Math.round(plugPlan.fps));
    panel.style.display='block';
    const candidates=row.candidates.map(c=>`<option value="${esc(c.id)}">帧${c.start_frame}–${c.end_frame} · 中位帧${c.midpoint_frame} · ${c.duration_s.toFixed(2)}s${c.strong?' · 较明确':' · 需复核'}</option>`).join('');
    panel.innerHTML=`<h3>Ep ${episode}：视频确认与0/1标签</h3>
        <p class="plug-help">绿=1，灰=0，蓝色短线=停顿候选，红色浅底=将裁剪的帧。当前预览使用输入帧编号；保存时自动映射到输出编号。使用左侧播放器控制双路同步播放。</p>
        <div class="plug-videos">${row.videos.map((v,index)=>`<figure><figcaption>${esc(v.camera)}</figcaption><video ${index===0?'controls':''} muted playsinline preload="metadata" src="${esc(v.url)}"></video></figure>`).join('')||'<p>未声明可播放的视频，仍可调整边界。</p>'}</div>
        <div id="plug-current" class="plug-current"></div><div id="plug-timeline"></div>
        <input id="plug-slider" type="range" min="0" max="${row.input_frame_count-1}" step="1" value="${plugFrame}" aria-label="插头标签当前帧">
        <div class="plug-buttons"><button id="plug-prev" class="secondary">上一帧</button><button id="plug-next" class="secondary">下一帧</button><button id="plug-jump-start" class="secondary">定位1起点</button><button id="plug-jump-release" class="secondary">定位松爪</button></div>
        <label for="plug-candidate">选择停顿候选（切换后自动采用中位帧）</label>
        <select id="plug-candidate">${candidates||'<option value="">未找到候选，请手动输入边界</option>'}</select>
        <div class="split" style="margin-top:10px"><div><label for="plug-start">1起点帧（包含）</label><input id="plug-start" type="number" min="0" max="${row.input_frame_count-1}" step="1" value="${row.start_frame??''}"></div>
        <div><label for="plug-release">松爪帧（包含）</label><input id="plug-release" type="number" min="0" max="${row.input_frame_count-1}" step="1" value="${row.release_frame??''}"></div></div>
        <div class="plug-buttons"><button id="plug-set-start" class="secondary">当前帧设为起点</button><button id="plug-set-release" class="secondary">当前帧设为松爪</button></div>
        <label class="check"><input id="plug-all-zero" type="checkbox" ${row.all_zero?'checked':''}>本段全部标0</label>
        <label class="check"><input id="plug-confirmed" type="checkbox" ${row.confirmed?'checked':''}>已按视频确认本段边界</label>
        <div class="plug-buttons"><button id="plug-apply" class="primary">应用本段修订</button><button id="plug-auto" class="secondary">恢复自动结果</button></div>
        <p class="plug-help">${esc(row.reason || '可直接使用自动结果；多候选可逐个查看。修改数字后请点击“应用本段修订”刷新预览。')}</p>`;
    $('plug-candidate').value=row.selected_candidate_id||'';
    $('plug-candidate').onchange=async e=>{
        if (!e.target.value) return;
        plugOverrides[String(episode)]={candidate_id:e.target.value,confirmed:false};
        plugDraftDirty=false;
        const c=row.candidates.find(c=>c.id===e.target.value);
        plugFrame=Math.max(0,c.midpoint_frame-Math.round(plugPlan.fps));
        await preview();
    };
    $('plug-slider').oninput=e=>showPlugFrame(row,Number(e.target.value),true);
    $('plug-prev').onclick=()=>showPlugFrame(row,plugFrame-1,true);
    $('plug-next').onclick=()=>showPlugFrame(row,plugFrame+1,true);
    $('plug-jump-start').onclick=()=>showPlugFrame(row,row.start_frame??0,true);
    $('plug-jump-release').onclick=()=>showPlugFrame(row,row.release_frame??row.input_frame_count-1,true);
    $('plug-timeline').onclick=e=>{const rect=e.currentTarget.getBoundingClientRect();showPlugFrame(row,((e.clientX-rect.left)/rect.width*740-20)/700*(row.input_frame_count-1),true);};
    for (const id of ['plug-start','plug-release','plug-all-zero','plug-confirmed']) {
        $(id).addEventListener('input',()=>{plugDraftDirty=true;});
        $(id).addEventListener('change',()=>{plugDraftDirty=true;});
    }
    $('plug-set-start').onclick=()=>{$('plug-start').value=plugFrame;plugDraftDirty=true;};
    $('plug-set-release').onclick=()=>{$('plug-release').value=plugFrame;plugDraftDirty=true;};
    $('plug-apply').onclick=async()=>{
        const override={all_zero:$('plug-all-zero').checked,confirmed:$('plug-confirmed').checked};
        if (!override.all_zero) {
            const start=$('plug-start').value.trim(),end=$('plug-release').value.trim();
            if (start==='' || end==='' || !Number.isInteger(Number(start)) || !Number.isInteger(Number(end))) {
                status('请输入起点和松爪的整数帧编号，或显式选择本段全0。','error'); return;
            }
            override.start_frame=Number(start);override.release_frame=Number(end);
            if (row.selected_candidate_id) override.candidate_id=row.selected_candidate_id;
        }
        plugOverrides[String(episode)]=override;
        plugDraftDirty=false;
        await preview();
    };
    $('plug-auto').onclick=async()=>{delete plugOverrides[String(episode)];plugDraftDirty=false;await preview();};
    const videos=Array.from(panel.querySelectorAll('video')),master=videos[0],renderedPlan=plugPlan;
    videos.forEach(v=>v.addEventListener('loadedmetadata',()=>{if(plugPlan===renderedPlan)v.currentTime=plugFrame/plugPlan.fps;},{once:true}));
    if (master) {
        master.addEventListener('timeupdate',()=>{
            if (plugPlan!==renderedPlan) return;
            // Browser media times may round an exact seek to integer microseconds.
            showPlugFrame(row,Math.floor(master.currentTime*plugPlan.fps+1e-3));
            videos.slice(1).forEach(v=>{if(Math.abs(v.currentTime-master.currentTime)>.12)v.currentTime=master.currentTime;});
        });
        master.addEventListener('play',()=>videos.slice(1).forEach(v=>v.play().catch(()=>{})));
        master.addEventListener('pause',()=>videos.slice(1).forEach(v=>v.pause()));
    }
    showPlugFrame(row,plugFrame);
}

$('input-path').addEventListener('input',()=>{plugPlan=null;plugOverrides={};plugEpisode=null;plugDraftDirty=false;});
