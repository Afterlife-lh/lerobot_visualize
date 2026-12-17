// Opt-in payload, warnings and green success-region rendering without a browser.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const elements = new Map();
const context = vm.createContext({
    document: { getElementById(id) {
        if (!elements.has(id)) elements.set(id, { value: '', checked: false, style: {}, innerHTML: '', addEventListener() {} });
        return elements.get(id);
    } },
});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../static/batch_tools.js'), 'utf8'), context);
assert.equal(context.payload().add_success_labels, false);
elements.get('add-success-labels').checked = true;
assert.equal(context.payload().add_success_labels, true);
const labels = { fps: 30, frame_budget: 30, labeled_episodes: 1, positive_frames: 30, warning_episodes: 1,
    episodes: [{ input_episode_index: 4, source_episode_index: 4, output_episode_index: 0,
        detected_tail_frames: 57, success_frame_count: 30, retained_success_seconds: 1,
        output_success_start: 27, output_success_end: 56, status: 'labeled' },
    { input_episode_index: 5, source_episode_index: 5, output_episode_index: 1, input_frame_count: 90,
        success_frame_count: 0, retained_success_seconds: 0, status: 'no_terminal_static_segment',
        reason: '<unsafe>' }] };
context.renderSuccessLabels(labels);
const panel = elements.get('success-labels-report');
assert.equal(panel.style.display, 'block');
assert.match(panel.className, /warning/);
assert.match(panel.innerHTML, /27–56/);
assert.match(panel.innerHTML, /无，全部为 0/);
assert.match(panel.innerHTML, /&lt;unsafe&gt;/);
assert.match(panel.innerHTML, /success_labels\.json/);
const affected = context.buildAffectedItems({ success_labels: labels });
assert.equal(affected.length, 2);
assert.equal(affected[0].success_frames, 30);
assert.equal(affected[1].length, 90);
const svg = context.curveSvg({ length: 90, x: [0, 89], series: [[0, 400]],
    trim_start: 6, trim_end: 27, success_start: 33, success_end: 62 });
assert.match(svg, /#86efac/);
const singleFrameSvg = context.curveSvg({ length: 8, x: [0, 7], series: [[0, 20]],
    trim_start: 0, trim_end: 0, success_start: 7, success_end: 7 });
assert.match(singleFrameSvg, /#86efac/);
context.renderSuccessLabels(undefined);
assert.equal(panel.style.display, 'none');
process.stdout.write('Success label UI tests passed\n');
