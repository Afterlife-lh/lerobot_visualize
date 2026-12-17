const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const elements = new Map();
const context = vm.createContext({document:{getElementById(id){
    if(!elements.has(id))elements.set(id,{value:'',checked:false,style:{},innerHTML:'',addEventListener(){},querySelectorAll(){return[];}});
    return elements.get(id);
},querySelectorAll(){return[];}}});
for(const file of ['batch_tools.js','plug_alignment.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../static',file),'utf8'),context);
assert.equal(context.payload().add_plug_labels,false);
elements.get('add-plug-labels').checked=true;
assert.equal(context.payload().add_plug_labels,true);
const row={input_episode_index:3,input_frame_count:100,output_frame_count:100,start_frame:30,release_frame:70,
    candidates:[{id:'20:40',start_frame:20,end_frame:40}],selected_candidate_id:'20:40',positive_frames:41,zero_frames:59,
    status:'auto',all_zero:false,reason:'<review>',keep_start:0,keep_end:99};
for(const [frame,label] of [[29,0],[30,1],[70,1],[71,0]])assert.equal(context.plugLabelAt(row,frame),label);
assert.equal(context.plugLabelAt({...row,status:'unresolved'},40),null);
assert.equal(context.plugLabelAt({...row,all_zero:true},40),0);
const svg=context.plugTimelineSvg(row,45);
assert.match(svg,/#86efac/);assert.match(svg,/#e2e8f0/);assert.match(svg,/1起点 30/);assert.match(svg,/松爪 70/);
assert.doesNotMatch(context.plugTimelineSvg({...row,all_zero:true},40),/#86efac/);
context.renderPlugLabels({episodes:[row],positive_frames:41,zero_frames:59,unresolved_episodes:0,fps:30,preview_token:'verified'});
assert.match(elements.get('plug-labels-report').innerHTML,/&lt;review&gt;/);
assert.equal(context.plugLabelPayload().plug_labels_preview_token,'verified');
const affected=context.buildAffectedItems({plug_labels:{episodes:[row]}});
assert.equal(affected[0].plug_positive_frames,41);
assert.equal(affected[0].length,100);
context.renderPlugLabels(null);
assert.equal(elements.get('plug-review').style.display,'none');
process.stdout.write('Plug labels UI tests passed\n');
