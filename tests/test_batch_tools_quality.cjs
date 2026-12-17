// Minimal DOM regression for the quality panel; no server or browser needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const elements = new Map();
const context = vm.createContext({
    document: { getElementById(id) {
        if (!elements.has(id)) elements.set(id, { style: {}, innerHTML: '', addEventListener() {} });
        return elements.get(id);
    } },
});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/batch_tools.js'), 'utf8'), context);
context.renderForceQuality({
    warning_episode_count: 1, thresholds_ms: { sample_gap: 30, feedback_age: 30 },
    warning_episodes: [{ output_episode_index: 47, original_episode_index: 48,
        warning_samples: 2, max_sample_gap_ms: 84.43,
        issue_counts: { sample_gap: 1, current_feedback_age: 2 } }],
});
const panel = elements.get('force-quality');
assert.equal(panel.style.display, 'block');
assert.match(panel.className, /warning/);
assert.match(panel.innerHTML, /47 \/ 48/);
assert.match(panel.innerHTML, /84\.43 ms/);
assert.match(panel.innerHTML, /force_control_quality\.json/);
context.renderForceQuality({ warning_episode_count: 0, thresholds_ms: {}, warning_episodes: [] });
assert.match(panel.innerHTML, /未发现时序警告/);
assert.doesNotMatch(panel.className, /warning/);
context.renderForceQuality(undefined);
assert.equal(panel.style.display, 'none');
assert.equal(panel.innerHTML, '');
process.stdout.write('Quality panel DOM tests passed\n');
