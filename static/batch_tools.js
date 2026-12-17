const $ = (id) => document.getElementById(id);
let currentAffected = [];
let currentCurves = new Map();
let progressTimer = null;
let browseTarget = null;
let lastPreviewPayload = null;
let previewGeneration = 0;

function readNumber(id) {
    const v = $(id).value.trim();
    return v === '' ? null : Number(v);
}

function payload() {
    return {
        input_path: $('input-path').value.trim(),
        output_path: $('output-path').value.trim(),
        auto_length_iqr: $('auto-length-iqr').checked,
        iqr_multiplier: readNumber('iqr-multiplier') ?? 1.5,
        trim_static_edges: $('trim-static').checked,
        trim_force_control: $('trim-force-control').checked,
        add_success_labels: $('add-success-labels').checked,
        add_plug_labels: $('add-plug-labels').checked,
        ...(typeof plugLabelPayload === 'function' ? plugLabelPayload() : {}),
        motion_threshold: readNumber('motion-threshold') ?? 10,
        margin_frames: readNumber('margin-frames') ?? 0,
        min_static_frames: readNumber('min-static-frames') ?? 1,
        joint_indices: $('joint-indices').value.trim(),
        motion_metric: 'euclidean',
        allow_empty: $('allow-empty').checked,
        skip_video_stats: $('skip-video-stats').checked,
        max_curve_episodes: 80,
        max_curve_points: 260,
        max_curve_dims: 8,
    };
}

function setBusy(busy) {
    $('preview-btn').disabled = busy;
    $('run-btn').disabled = busy;
}

function updateProgress(data) {
    $('progress-box').style.display = 'block';
    $('progress-title').textContent = data.title || '处理中';
    $('progress-detail').textContent = data.detail || '';
    const pct = data.percent == null ? 0 : Math.max(0, Math.min(100, Number(data.percent)));
    $('progress-fill').style.width = `${pct}%`;
    const count = data.total ? ` · ${data.current || 0}/${data.total}` : '';
    $('progress-meta').textContent = `${pct}%${count}`;
}

function startProgressPolling() {
    stopProgressPolling(false);
    $('progress-box').style.display = 'block';
    updateProgress({ title: '正在启动', detail: '等待服务端开始处理...', percent: 0 });
    progressTimer = setInterval(async () => {
        try {
            const res = await fetch('/api/save_progress');
            const data = await res.json();
            updateProgress(data);
            if (data.stage === 'done' || data.stage === 'error') {
                stopProgressPolling(true);
            }
        } catch (_e) {
            // Keep polling; the final run request will surface errors.
        }
    }, 600);
}

function stopProgressPolling(keepVisible = true) {
    if (progressTimer) {
        clearInterval(progressTimer);
        progressTimer = null;
    }
    if (!keepVisible) $('progress-box').style.display = 'none';
}

function status(text, kind = '') {
    const el = $('status');
    el.textContent = text || '';
    el.className = `status ${kind}`;
    el.style.display = text ? 'block' : 'none';
}

async function post(url, body) {
    const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
}

function fmtInt(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
    return Number(v).toLocaleString('en-US');
}

function fmtFixed(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
    return Number(v).toFixed(digits);
}

function summaryItem(num, label, cls = '') {
    return `<div class="summary-item ${cls}">
        <div class="num">${esc(num)}</div>
        <div class="label">${esc(label)}</div>
    </div>`;
}

function renderSummary(plan) {
    const force = plan.force_control_crop;
    const iqr = plan.length_iqr || {};
    const iqrText = iqr.enabled && iqr.lower !== null
        ? `${fmtFixed(iqr.lower)} - ${fmtFixed(iqr.upper)}`
        : '未启用';
    const keepRatio = plan.total_frames
        ? `${fmtFixed((plan.keep_frames / plan.total_frames) * 100, 1)}%`
        : '-';
    $('summary').innerHTML = `
        <div class="summary-card">
            <h3>数据规模</h3>
            <div class="summary-pair">
                ${summaryItem(fmtInt(plan.total_episodes), '原始 episodes')}
                ${summaryItem(fmtInt(plan.total_frames), '原始 frames')}
                ${summaryItem(fmtInt(plan.keep_episodes), '保留 episodes', 'ok')}
                ${summaryItem(fmtInt(plan.keep_frames), `保留 frames · ${keepRatio}`, 'ok')}
            </div>
        </div>
        <div class="summary-card">
            <h3>处理影响</h3>
            <div class="summary-pair">
                ${summaryItem(fmtInt(plan.delete_episode_count), 'IQR 删除 episodes', 'warn')}
                ${summaryItem(fmtInt(plan.delete_episode_frames), 'IQR 删除 frames', 'warn')}
                ${summaryItem(fmtInt(plan.static_trims.length), '裁剪静止段 episodes', 'primary')}
                ${summaryItem(fmtInt(plan.trim_frame_count), '裁剪静止段 frames', 'primary')}
            </div>
        </div>
        <div class="summary-card">
            <h3>IQR 长度保留区间</h3>
            <div class="iqr-range">${esc(iqrText)}</div>
            <div class="iqr-sub">
                Q1 ${esc(fmtFixed(iqr.q1))} · Q3 ${esc(fmtFixed(iqr.q3))}<br>
                IQR ${esc(fmtFixed(iqr.iqr))} · k ${esc(fmtFixed(iqr.multiplier, 2))}
            </div>
        </div>
        ${force?.enabled ? `<div class="summary-card">
            <h3>电流 / 夹爪同步裁剪</h3>
            <div class="summary-pair">
                ${summaryItem(fmtInt(force.episodes), '对齐 episodes', 'ok')}
                ${summaryItem(fmtInt(force.decision_frames), '对齐决策帧', 'ok')}
            </div>
            <div class="iqr-sub">保留原始物理时钟；完整原始上下文另存至 force_control_source/。</div>
        </div>` : ''}`;
}

function renderForceQuality(quality) {
    const panel = $('force-quality');
    panel.innerHTML = '';
    panel.style.display = quality ? 'block' : 'none';
    if (!quality) return;
    const warned = quality.warning_episode_count || 0;
    const limits = quality.thresholds_ms || {};
    const rows = (quality.warning_episodes || []).map(ep => {
        const counts = ep.issue_counts || {};
        return `<tr>
            <td>${esc(ep.output_episode_index)} / ${esc(ep.original_episode_index)}</td>
            <td>${fmtInt(ep.warning_samples)}</td>
            <td>${fmtInt(counts.sample_gap || 0)}</td>
            <td>${fmtFixed(ep.max_sample_gap_ms, 2)} ms</td>
            <td>${fmtInt(counts.current_feedback_age || 0)} / ${fmtInt(counts.joint_feedback_age || 0)} / ${fmtInt(counts.gripper_feedback_age || 0)}</td>
            <td>${fmtInt(counts.feedback_time_missing || 0)}</td>
        </tr>`;
    }).join('');
    panel.className = `force-quality ${warned ? 'warning' : ''}`;
    panel.innerHTML = `<b>电流 / 夹爪时序质量：${warned ? `${fmtInt(warned)} 段存在警告` : '未发现时序警告'}</b>
        <p>采样间隔 / 反馈年龄超过 ${fmtFixed(limits.sample_gap, 0)} / ${fmtFixed(limits.feedback_age, 0)} ms 会提示。仅报告，不自动删帧、不插值电流。</p>
        ${rows ? `<div class="quality-scroll"><table><thead><tr>
            <th>输出 / 原始 episode</th><th>异常样本</th><th>间隔异常</th><th>最大间隔</th><th>过旧：电流 / 关节 / 夹爪</th><th>缺时间戳</th>
        </tr></thead><tbody>${rows}</tbody></table></div>` : ''}
        <p>导出后完整位置和分类计数见 meta/force_control_quality.json。结构错误会阻止导出；局部警告不改变保留片段。</p>`;
}

function renderPlan(plan) {
    renderSummary(plan);
    renderForceQuality(plan.force_control_crop?.quality);
    renderSuccessLabels(plan.success_labels);
    if (typeof renderPlugLabels === 'function') renderPlugLabels(plan.plug_labels);
    renderEpisodeSelector(plan);
}

function renderSuccessLabels(labels) {
    const panel = $('success-labels-report');
    panel.innerHTML = '';
    panel.style.display = labels ? 'block' : 'none';
    if (!labels) return;
    panel.className = `force-quality ${labels.warning_episodes ? 'warning' : ''}`;
    const rows = (labels.episodes || []).map(row => `<tr>
        <td>${esc(row.output_episode_index)} / ${esc(row.source_episode_index)}</td>
        <td>${fmtInt(row.detected_tail_frames)}</td>
        <td>${fmtInt(row.success_frame_count)} (${fmtFixed(row.retained_success_seconds, 3)}s)</td>
        <td>${row.success_frame_count ? `${esc(row.output_success_start)}–${esc(row.output_success_end)}` : '无，全部为 0'}</td>
        <td>${esc(row.reason || '已标注')}</td>
    </tr>`).join('');
    panel.innerHTML = `<b>结束标志添加（秦锋实验用）</b>
        <p>字段 success：[1] float32，0=未结束，1=成功。保留 ${fmtInt(labels.labeled_episodes)} 段的 ${fmtInt(labels.positive_frames)} 个成功帧；${fmtInt(labels.warning_episodes)} 段没有有效尾部静止段。</p>
        <p>按 ${fmtFixed(labels.fps, 3)} FPS，最多保留 ${fmtInt(labels.frame_budget)} 帧（1 秒）。静止检测沿用左侧 action 滑窗及阈值；请人工确认任务确实成功。
        ${labels.replaces_existing_success ? '已有 success 将被重新生成。' : ''}</p>
        <div class="quality-scroll"><table><thead><tr>
            <th>输出 / 原始 episode</th><th>候选尾部静止帧</th><th>成功帧 / 时长</th><th>输出成功帧范围（含端点）</th><th>状态 / 原因</th>
        </tr></thead><tbody>${rows}</tbody></table></div>
        <p>曲线绿色区域为保留的成功帧，红色为删除帧；完整映射保存至 meta/success_labels.json。</p>`;
}

const COLORS = ['#1f7aec', '#e11d48', '#059669', '#9333ea', '#d97706', '#0891b2', '#4f46e5', '#be123c'];

function esc(s) {
    return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
}

function xScale(x, maxX, left, width) {
    if (maxX <= 0) return left;
    return left + (x / maxX) * width;
}

function yScale(y, minY, maxY, top, height) {
    if (maxY <= minY) return top + height / 2;
    return top + height - ((y - minY) / (maxY - minY)) * height;
}

function linePath(xs, ys, minY, maxY, maxX, left, top, width, height) {
    return ys.map((y, i) => {
        const cmd = i === 0 ? 'M' : 'L';
        return `${cmd}${xScale(xs[i], maxX, left, width).toFixed(1)},${yScale(y, minY, maxY, top, height).toFixed(1)}`;
    }).join(' ');
}

function curveSvg(item) {
    if (item.error || !item.series || !item.series.length) {
        return `<div class="empty">${esc(item.error || '无曲线数据')}</div>`;
    }
    const w = 760, h = 170, left = 34, top = 12, right = 10, bottom = 22;
    const pw = w - left - right, ph = h - top - bottom;
    const xs = item.x || [];
    const values = item.series.flat().filter(Number.isFinite);
    const minY = Math.min(...values);
    const maxY = Math.max(...values);
    const pad = Math.max((maxY - minY) * 0.08, 1e-9);
    const lo = minY - pad, hi = maxY + pad;
    const maxX = Math.max(1, item.length - 1);
    const startW = item.trim_start > 0 ? xScale(item.trim_start, maxX, left, pw) - left : 0;
    const endX = item.trim_end > 0 ? xScale(item.length - item.trim_end, maxX, left, pw) : left + pw;
    const endW = item.trim_end > 0 ? left + pw - endX : 0;
    const phaseStart = item.plug_start ?? item.success_start;
    const phaseEnd = item.plug_end ?? item.success_end;
    const successX = phaseStart != null ? xScale(Math.max(0, phaseStart - 0.5), maxX, left, pw) : 0;
    const successW = phaseEnd != null
        ? xScale(Math.min(item.length - 1, phaseEnd + 0.5), maxX, left, pw) - successX : 0;
    const lines = item.series.map((ys, i) => {
        const d = linePath(xs, ys, lo, hi, maxX, left, top, pw, ph);
        return `<path d="${d}" fill="none" stroke="${COLORS[i % COLORS.length]}" stroke-width="1.4" opacity="0.92"/>`;
    }).join('');
    return `<svg class="curve-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="#fff"/>
        ${startW > 0 ? `<rect x="${left}" y="${top}" width="${startW}" height="${ph}" fill="#fecaca" opacity="0.45"/>` : ''}
        ${endW > 0 ? `<rect x="${endX}" y="${top}" width="${endW}" height="${ph}" fill="#fecaca" opacity="0.45"/>` : ''}
        ${successW > 0 ? `<rect x="${successX}" y="${top}" width="${successW}" height="${ph}" fill="#86efac" opacity="0.5"/>` : ''}
        <line x1="${left}" y1="${top}" x2="${left}" y2="${top + ph}" stroke="#cfd8df"/>
        <line x1="${left}" y1="${top + ph}" x2="${left + pw}" y2="${top + ph}" stroke="#cfd8df"/>
        <text x="2" y="${top + 10}" font-size="10" fill="#60717f">${hi.toExponential(1)}</text>
        <text x="2" y="${top + ph}" font-size="10" fill="#60717f">${lo.toExponential(1)}</text>
        ${lines}
    </svg>`;
}

function buildAffectedItems(plan) {
    const byEp = new Map();
    for (const row of plan.length_deletions || []) {
        byEp.set(Number(row.episode_index), {
            episode_index: Number(row.episode_index),
            length: row.length,
            length_reason: row.reason,
            trim_start: 0,
            trim_end: 0,
            max_motion: null,
            type: 'IQR 长度删除',
        });
    }
    for (const row of plan.static_trims || []) {
        const ep = Number(row.episode_index);
        const item = byEp.get(ep) || {
            episode_index: ep,
            length: row.length,
            length_reason: '',
            type: '静止段裁剪',
        };
        item.trim_start = row.trim_start || 0;
        item.trim_end = row.trim_end || 0;
        item.max_motion = row.max_motion;
        item.keep_start = row.keep_start;
        item.keep_end = row.keep_end;
        if (item.length_reason) item.type = 'IQR 长度删除 + 静止段裁剪';
        byEp.set(ep, item);
    }
    for (const row of plan.success_labels?.episodes || []) {
        const ep = Number(row.input_episode_index);
        const item = byEp.get(ep) || { episode_index: ep, type: '结束标志添加', trim_start: 0, trim_end: 0 };
        item.length = item.length ?? row.input_frame_count;
        item.success_frames = row.success_frame_count;
        item.success_status = row.status;
        if (!item.type.includes('结束标志')) item.type += ' + 结束标志';
        byEp.set(ep, item);
    }
    for (const row of plan.plug_labels?.episodes || []) {
        const ep = Number(row.input_episode_index);
        const item = byEp.get(ep) || {episode_index:ep,type:'插头阶段标签',trim_start:0,trim_end:0};
        item.length = row.input_frame_count;
        item.plug_positive_frames = row.positive_frames;
        if (!item.type.includes('插头阶段')) item.type += ' + 插头阶段标签';
        byEp.set(ep,item);
    }
    return Array.from(byEp.values()).sort((a, b) => a.episode_index - b.episode_index);
}

function renderEpisodeSelector(plan) {
    const previousEpisode = $('episode-select').value;
    currentAffected = buildAffectedItems(plan);
    currentCurves = new Map((plan.curve_previews || []).map(item => [Number(item.episode_index), item]));
    const select = $('episode-select');
    if (!currentAffected.length) {
        select.disabled = true;
        select.innerHTML = '<option value="">无受影响 episode</option>';
        $('affected-note').textContent = '没有 episode 会被删除或裁剪';
        $('episode-info').innerHTML = '';
        $('curve-panel').innerHTML = '<div class="empty">无受影响 episode 曲线</div>';
        return;
    }
    select.disabled = false;
    select.innerHTML = currentAffected.map(item => {
        const suffix = item.trim_start || item.trim_end
            ? ` · 裁 ${item.trim_start || 0}/${item.trim_end || 0}`
            : '';
        return `<option value="${item.episode_index}">Episode ${item.episode_index} · ${item.length} 帧 · ${esc(item.type)}${suffix}</option>`;
    }).join('');
    $('affected-note').textContent = `共 ${currentAffected.length} 个受影响 episode，选择一个查看动作曲线`;
    select.value = currentAffected.some(row => String(row.episode_index) === previousEpisode)
        ? previousEpisode : String(currentAffected[0].episode_index);
    renderSelectedEpisode();
}

async function renderSelectedEpisode() {
    const ep = Number($('episode-select').value);
    if (typeof plugCanSwitchEpisode === 'function' && !plugCanSwitchEpisode(ep)) return;
    const item = currentAffected.find(x => x.episode_index === ep);
    if (!item) return;
    if (typeof renderPlugEpisode === 'function') renderPlugEpisode(ep);
    $('episode-info').innerHTML = [
        infoChip(item.episode_index, 'Episode'),
        infoChip(item.length, '长度'),
        infoChip(item.type, '处理类型'),
        infoChip(item.trim_start || 0, '裁剪开头'),
        infoChip(item.trim_end || 0, '裁剪结尾'),
        ...(item.success_frames == null ? [] : [infoChip(item.success_frames, '保留成功帧')]),
        infoChip(item.max_motion == null ? '-' : Number(item.max_motion).toExponential(3), '最大运动量'),
    ].join('');
    const curve = currentCurves.get(ep);
    if (!curve) {
        $('curve-panel').innerHTML = '<div class="empty">正在加载此 episode 的曲线...</div>';
        await loadEpisodeCurve(ep);
        if (Number($('episode-select').value) !== ep) return;
        const loaded = currentCurves.get(ep);
        if (!loaded) {
            $('curve-panel').innerHTML = '<div class="empty">此 episode 没有 action/state 曲线数据</div>';
            return;
        }
        return renderCurvePanel(item, loaded);
    }
    renderCurvePanel(item, curve);
}

function renderCurvePanel(item, curve) {
    const legend = (curve.names || []).slice(0, curve.dim_count || 0).map((name, i) =>
        `<span><span class="legend-dot" style="background:${COLORS[i % COLORS.length]}"></span>${esc(name)}</span>`
    ).join('');
    $('curve-panel').innerHTML = `<div class="curve-card">
        <div class="curve-head">
            <span><b>Episode ${curve.episode_index}</b> · ${esc(curve.source || 'n/a')} · ${curve.length || 0} 帧</span>
            <span>${esc(item.length_reason || '')}</span>
        </div>
        ${curveSvg(curve)}
        <div class="curve-legend">${legend}</div>
    </div>`;
}

function infoChip(value, label) {
    return `<div class="info-chip"><b>${esc(value)}</b>${esc(label)}</div>`;
}

async function loadEpisodeCurve(ep) {
    if (!lastPreviewPayload) return;
    const requestPayload = lastPreviewPayload;
    try {
        const data = await post('/api/batch_tools/episode_curve', {
            ...requestPayload,
            episode_index: ep,
            max_curve_points: 260,
            max_curve_dims: 8,
        });
        if (lastPreviewPayload === requestPayload && data.curve) currentCurves.set(Number(ep), data.curve);
    } catch (e) {
        status(`加载 Episode ${ep} 曲线失败: ${e.message}`, 'error');
    }
}

async function preview() {
    if ($('add-plug-labels').checked && typeof plugHasDraft === 'function' && plugHasDraft()) {
        status('请先点击“应用本段修订”或“恢复自动结果”，再重新预览。','warning'); return;
    }
    status('正在生成预览...');
    const generation = ++previewGeneration;
    setBusy(true);
    try {
        lastPreviewPayload = payload();
        const requestPayload = lastPreviewPayload;
        const data = await post('/api/batch_tools/preview', requestPayload);
        if (generation !== previewGeneration || requestPayload.input_path !== $('input-path').value.trim()) return;
        renderPlan(data.plan);
        const warned = data.plan.force_control_crop?.quality?.warning_episode_count || 0;
        const labelWarnings = data.plan.success_labels?.warning_episodes || 0;
        const plugWarnings = data.plan.plug_labels?.unresolved_episodes || 0;
        const notes = [warned ? `${warned} 段存在高频质量警告，不会自动删帧` : '',
            labelWarnings ? `${labelWarnings} 段未找到有效尾部静止段，success 将全部为 0` : '',
            plugWarnings ? `${plugWarnings} 段插头标签边界未决，需手动调整或设为全0后才能保存` : ''].filter(Boolean);
        status(notes.length ? `预览完成：${notes.join('；')}。详见右侧报告。` : '预览完成', notes.length ? 'warning' : 'ok');
    } catch (e) {
        status(e.message, 'error');
    } finally {
        if (generation === previewGeneration) setBusy(false);
    }
}

async function run() {
    if ($('add-plug-labels').checked && typeof plugHasDraft === 'function' && plugHasDraft()) {
        status('本段边界修改尚未应用，请先应用修订，避免保存旧标签。','warning'); return;
    }
    const body = payload();
    if (!body.output_path) {
        status('请指定输出数据集路径', 'error');
        return;
    }
    if (!confirm(`确认执行批量裁剪并保存到:\n${body.output_path}`)) return;
    status('正在执行批处理并保存，数据集较大时需要等待...');
    setBusy(true);
    startProgressPolling();
    try {
        const data = await post('/api/batch_tools/run', body);
        if (data.plan.force_control_crop && data.result?.force_control_crop?.quality) {
            data.plan.force_control_crop.quality = data.result.force_control_crop.quality;
        }
        renderPlan(data.plan);
        updateProgress({ title: '保存完成', detail: `数据集已保存到: ${data.path}`, percent: 100, current: 1, total: 1 });
        const keys = data.stats_keys || [];
        const hasState = keys.includes('observation.state');
        const numericKeys = keys.filter(k => k === 'observation.state' || k === 'action');
        const skipNote = data.skip_video_stats ? '已跳过视频统计；' : '';
        const stateNote = hasState
            ? `已计算数值统计: ${numericKeys.join(', ') || 'observation.state'}`
            : `未在 stats.json 中发现 observation.state，已有 keys: ${keys.join(', ') || 'none'}`;
        const forceNote = data.result?.force_control_crop?.complete
            ? '\n电流/夹爪及决策时间已同步裁剪，映射见 meta/force_control_crop.json；完整滤波上下文已另存。'
            : '';
        const warned = data.result?.force_control_crop?.quality?.warning_episode_count || 0;
        const qualityNote = data.result?.force_control_crop?.complete
            ? `\n高频质量报告：meta/force_control_quality.json；${warned} 段有警告，未自动删除样本。`
            : '';
        const labelResult = data.result?.success_labels;
        const successNote = labelResult?.complete
            ? `\n已写入 success：${labelResult.positive_frames} 个成功帧；${labelResult.warning_episodes} 段无有效尾部静止段。映射见 meta/success_labels.json。` : '';
        const plugNote = data.result?.plug_labels?.complete ? `\n已写入 insertion_phase：1=${data.result.plug_labels.positive_frames}帧，0=${data.result.plug_labels.zero_frames}帧；边界记录见 meta/plug_alignment_labels.json。` : '';
        status(`保存完成: ${data.path}\n${skipNote}${stateNote}${forceNote}${qualityNote}${successNote}${plugNote}`, !hasState ? 'error' : (warned || labelResult?.warning_episodes) ? 'warning' : 'ok');
    } catch (e) {
        status(e.message, 'error');
        updateProgress({ title: '执行失败', detail: e.message, percent: 0 });
    } finally {
        stopProgressPolling(true);
        setBusy(false);
    }
}

$('preview-btn').addEventListener('click', preview);
$('run-btn').addEventListener('click', run);
$('episode-select').addEventListener('change', renderSelectedEpisode);

async function openBrowse(targetInputId) {
    browseTarget = targetInputId;
    const initial = $(targetInputId).value.trim();
    $('browse-title').textContent = targetInputId === 'output-path'
        ? '选择/输入输出目录'
        : '选择输入数据集目录';
    $('browse-modal').classList.add('active');
    await browseTo(initial);
}

async function browseTo(path) {
    try {
        const resp = await fetch(`/api/browse?path=${encodeURIComponent(path || '')}`);
        const data = await resp.json();
        if (data.error) {
            $('browse-current').textContent = data.error;
            $('browse-list').innerHTML = '';
            return;
        }
        $('browse-current').textContent = data.current || '/';
        $('browse-input').value = data.current || '';
        const list = $('browse-list');
        list.innerHTML = '';
        if (data.parent !== undefined && data.parent !== data.current) {
            const up = document.createElement('div');
            up.className = 'dir-item parent';
            up.textContent = '↑ 上级目录';
            up.addEventListener('click', () => browseTo(data.parent));
            list.appendChild(up);
        }
        for (const d of (data.dirs || [])) {
            const item = document.createElement('div');
            item.className = 'dir-item';
            item.textContent = '[DIR] ' + d.name;
            item.addEventListener('click', () => browseTo(d.path));
            list.appendChild(item);
        }
    } catch (e) {
        status(`浏览失败: ${e.message}`, 'error');
    }
}

$('input-browse').addEventListener('click', () => openBrowse('input-path'));
$('output-browse').addEventListener('click', () => openBrowse('output-path'));
$('browse-input').addEventListener('keydown', ev => {
    if (ev.key === 'Enter') browseTo($('browse-input').value.trim());
});
$('browse-cancel').addEventListener('click', () => $('browse-modal').classList.remove('active'));
$('browse-ok').addEventListener('click', () => {
    if (browseTarget) {
        $(browseTarget).value = $('browse-input').value.trim() || $('browse-current').textContent.trim();
    }
    $('browse-modal').classList.remove('active');
});
