const $ = (id) => document.getElementById(id);
let progressTimer = null;

function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
}

function setStatus(message, kind = '') {
    const node = $('status');
    node.textContent = message || '';
    node.className = `status ${kind}`;
    node.style.display = message ? 'block' : 'none';
}

function setBusy(busy) {
    $('start-btn').disabled = Boolean(busy);
    $('input-path').disabled = Boolean(busy);
    $('output-path').disabled = Boolean(busy);
    $('force-key').disabled = Boolean(busy);
}

function updateProgress(data) {
    const total = Number(data.total || 0);
    const current = Number(data.current || 0);
    const rawPercent = data.percent == null
        ? (total > 0 ? current * 100 / total : 0)
        : Number(data.percent);
    const percent = Math.max(0, Math.min(100, Number.isFinite(rawPercent) ? rawPercent : 0));
    $('progress-title').textContent = data.title || '处理中';
    $('progress-detail').textContent = data.detail || '';
    $('progress-fill').style.width = `${percent}%`;
    $('progress-meta').textContent = total > 0
        ? `${Math.round(percent)}% · ${current}/${total}`
        : `${Math.round(percent)}%`;
}

function stopPolling() {
    if (progressTimer) {
        clearInterval(progressTimer);
        progressTimer = null;
    }
}

function renderResult(result) {
    if (!result) return;
    $('result-card').innerHTML = `
        <strong>处理完成</strong><br>
        输出路径：<code>${esc(result.path)}</code><br>
        episodes：${esc(result.episodes)}　帧数：${esc(result.frames)}<br>
        字段：${esc(result.force_key)}　零点帧数：${esc(result.baseline_frames)}
    `;
    $('result-card').style.display = 'block';
}

async function readProgress() {
    const response = await fetch('/api/force-zero/progress', { cache: 'no-store' });
    const data = await response.json();
    updateProgress(data);

    if (data.stage === 'done') {
        stopPolling();
        setBusy(false);
        setStatus('力值归零处理已完成。', 'ok');
        renderResult(data.result);
    } else if (data.stage === 'error') {
        stopPolling();
        setBusy(false);
        setStatus(data.error || data.detail || '处理失败', 'error');
    }
}

function startPolling() {
    stopPolling();
    readProgress().catch(() => {});
    progressTimer = setInterval(() => {
        readProgress().catch(() => {});
    }, 700);
}

async function postJson(url, body) {
    const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok || data.error) {
        throw new Error(data.error || `HTTP ${response.status}`);
    }
    return data;
}

async function startForceZero() {
    const inputPath = $('input-path').value.trim();
    const outputPath = $('output-path').value.trim();
    const forceKey = $('force-key').value.trim() || 'observation.force';
    if (!inputPath || !outputPath) {
        setStatus('请先填写输入数据集路径和输出数据集路径。', 'error');
        return;
    }

    $('result-card').style.display = 'none';
    setStatus('任务已提交，正在后台处理全部 episode...', '');
    setBusy(true);
    updateProgress({ title: '正在启动', detail: '检查路径并等待后台任务...', percent: 0 });
    try {
        await postJson('/api/force-zero/start', {
            input_path: inputPath,
            output_path: outputPath,
            force_key: forceKey,
            baseline_frames: 15,
        });
        startPolling();
    } catch (error) {
        setBusy(false);
        updateProgress({ title: '无法启动', detail: error.message || String(error), percent: 0 });
        setStatus(error.message || String(error), 'error');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    $('start-btn').addEventListener('click', startForceZero);
});
