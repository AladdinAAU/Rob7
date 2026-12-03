"""Exercise the browser renderer against bounded-plan result contracts."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser renderer checks")
def test_optional_diagnostics_show_actual_coverage_and_helper_role():
    html = (Path(__file__).resolve().parents[2] / 'src' / 'rob7_scene_graph_viewer' / "rob7_scene_graph_viewer" / "index.html").read_text(encoding="utf-8")
    renderer = html.split("    function renderTaskTrace(result) {", 1)[1].split("    let resultText", 1)[0]
    result = dict(
        reply="Which room should I inspect for food?",
        intent=dict(target="food", target_terms=[]),
        regional_plan=dict(
            region_catalog=[dict(id="a", name="kitchen"), dict(id="b", name="dining room")],
            region_ranking=[dict(region_id="a", score=None, reason="Food search."), dict(region_id="b", score=None, reason="Food search.")],
            selected_region_ids=["a", "b"],
            inspected_pages=[dict(region_id="a", page=1)],
            total_pages=4,
            remaining_pages=3,
            region_scan_complete=False,
            unassigned_scanned=False,
            ranking_complete=False,
            limit_reason="time_budget",
            ranked_candidates=[dict(candidate_id=205, region_id=None, role="functional_helper", reason="Inspect for food.")],
            shortlist_truncated=False,
            help_question="Which room should I inspect for food?",
            scope="Only listed pages inspected.",
        ),
    )
    script = """
const assert = require('node:assert/strict');
function node() { return {textContent:'', children:[], replaceChildren(){this.children=[];}, append(n){this.children.push(n);}}; }
const nodes = {'task-trace':node(), 'task-reply':node()};
const $ = id => nodes[id];
const document = {createElement:node};
const graph = {objects:{205:{detector_label:'refrigerator'}}};
""" + "function renderTaskTrace(result) {" + renderer + "\nrenderTaskTrace(" + json.dumps(result) + ");\n" + r"""
const text = nodes['task-trace'].children.map(n => n.textContent).join('\n');
assert.equal(nodes['task-reply'].textContent, '');
assert.match(text, /1 page inspected: a/);
assert.match(text, /Selected; no page inspected: b/);
assert.match(text, /1\/4 pages inspected/);
assert.match(text, /3 pages remain; coverage is partial/);
assert.match(text, /Reasoning time budget reached/);
assert.match(text, /Cross-region candidate comparison is incomplete/);
assert.match(text, /No separate page of unassigned objects was inspected/);
assert.match(text, /refrigerator · unassigned/);
assert.match(text, /Search helper; does not establish the requested object/);
assert.doesNotMatch(text, /null\/100|Explicit room restriction applied/);
renderTaskTrace({status:'running', operation:'task', stage:'inspect_region', region_id:'b', page:1, pages_in_region:2, completed_pages:1, total_pages:4, page_limit:3});
const progress = nodes['task-trace'].children.map(n => n.textContent).join('\n');
assert.match(progress, /1\/4 pages completed · at most 3 pages/);
assert.equal(nodes['task-reply'].textContent, '');
renderTaskTrace({outcome:'need_clarification', reply:'Where should I look?', limit_reason:'time_budget', elapsed_s:2.13});
const noRegion = nodes['task-trace'].children.map(n => n.textContent).join('\n');
assert.equal(nodes['task-reply'].textContent, '');
assert.match(noRegion, /Reasoning time budget reached/);
assert.match(noRegion, /Completed in 2.1s/);
"""
    checked = subprocess.run([shutil.which("node"), "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert checked.returncode == 0, checked.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser renderer checks")
def test_product_ui_renders_inspection_point_and_loads_diagnostics_on_demand():
    html = (Path(__file__).resolve().parents[2] / 'src' / 'rob7_scene_graph_viewer' / "rob7_scene_graph_viewer" / "index.html").read_text(encoding="utf-8")
    answer = "function renderTaskAnswer(answer) {" + html.split("    function renderTaskAnswer(answer) {", 1)[1].split("    function renderTaskTrace", 1)[0]
    marker = "function point(n) {" + html.split("    function point(n) {", 1)[1].split("    function draw()", 1)[0]
    refresh = "async function refresh() {" + html.split("    async function refresh() {", 1)[1].split("    refresh();", 1)[0]
    diagnostics = html.split('<details id="task-diagnostics">', 1)[1].split("</details>", 1)[0]
    assert 'id="task-trace"' in diagnostics and 'id="result"' in diagnostics
    assert 'id="task-reply"' not in diagnostics
    script = r"""
const assert = require('node:assert/strict');
const elements = {'task-reply':{textContent:''},'task-waypoint':{textContent:''},'task-diagnostics':{open:false},'status':{textContent:''}};
const $ = id => elements[id];
let taskWaypoint = null, draws = 0, ox = 10, oy = 20, scale = 2;
function draw(){draws++;}
const arcs=[], labels=[];
const ctx={save(){},restore(){},setLineDash(){},beginPath(){},arc(...args){arcs.push(args);},moveTo(){},lineTo(){},stroke(){},fillText(...args){labels.push(args);}};
""" + marker + answer + r"""
renderTaskAnswer({reply:'I can inspect the refrigerator for food.', waypoint:{frame_id:'map',position:[-3.2,-2.27,-.03],purpose:'inspect',navigation_validated:false,dry_run:true}});
assert.equal(elements['task-reply'].textContent,'I can inspect the refrigerator for food.');
assert.match(elements['task-waypoint'].textContent,/Inspection point: \(-3.20, -2.27\)/);
drawWaypoint();
assert.equal(arcs.length,1);
assert.ok(Math.abs(arcs[0][0]-3.6)<1e-9 && Math.abs(arcs[0][1]-24.54)<1e-9);
assert.equal(labels[0][0],'Inspection point');
renderTaskAnswer({reply:'Which room should I check?',waypoint:null});
assert.equal(elements['task-reply'].textContent,'Which room should I check?');
assert.equal(elements['task-waypoint'].textContent,'');
assert.equal(taskWaypoint,null);
drawWaypoint();
assert.equal(arcs.length,1);
let capabilities={task_query:true}, answerText='', resultText='', revision=1, graph={}, nodes=[], edges=[];
const requested=[];
async function fetch(path){requested.push(path);return {ok:true,json:async()=>({revision:1}),text:async()=>path==='/api/answer'?JSON.stringify({reply:'Where should I look?',waypoint:null}):JSON.stringify({outcome:'need_clarification',reply:'Where should I look?'})};}
function renderTaskTrace(){}
function setTimeout(){}
""" + refresh + r"""
(async()=>{
  await refresh();
  assert.deepEqual(requested,['/api/graph','/api/answer']);
  assert.equal(elements['task-reply'].textContent,'Where should I look?');
  elements['task-diagnostics'].open=true;
  requested.length=0;
  await refresh();
  assert.deepEqual(requested,['/api/graph','/api/answer','/api/result']);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    checked = subprocess.run([shutil.which("node"), "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert checked.returncode == 0, checked.stderr
