"""Independent set recomputation and real offline Edge display checks."""
import collections
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl'

def public(step):return step['obs'],tuple(sorted(step['admissible']))

def main():
    saved={r['unit_id']:r for r in map(json.loads,(OUT/'episode_metrics.jsonl').read_text(encoding='utf8').splitlines())}
    checked=0
    for raw in SOURCE.open('rb'):
        row=json.loads(raw);history=set();views=set();transitions=set();out=collections.defaultdict(set)
        root=public(row['branches'][0]['steps'][0])
        for branch in row['branches']:
            for i,action in enumerate(branch['actions']):
                before,after=branch['steps'][i:i+2]
                history.add(tuple(branch['actions'][:i+1]))
                if action=='INVALID' or action not in before['admissible'] or after['obs'].strip().casefold()=='nothing happens.':continue
                views.add(public(after));transitions.add((public(before),action,public(after)))
                out[tuple(branch['actions'][:i])].add(action)
        expected=dict(unique_history_edges=len(history),valid_unique_public_views_excluding_root=len(views-{root}),
                      valid_unique_public_transitions=len(transitions),multi_valid_action_prefix_nodes=sum(len(a)>=2 for a in out.values()))
        assert all(saved[row['unit_id']][k]==v for k,v in expected.items())
        assert saved[row['unit_id']]['source_line_sha256']==hashlib.sha256(raw).hexdigest()
        checked+=1
    page=(OUT/'node_information.html').read_text(encoding='utf8')
    for name in ['analyze_node_information.py','render_summary.py','node_information.html','METRIC_PLAN.md']:
        text=(OUT/name).read_text(encoding='utf8');assert chr(65533) not in text and chr(63)*3 not in text,name
    injection=r'''<script>let checks=0;let timer=setInterval(()=>{if(!window.NODE_INFO_READY)return;clearInterval(timer);let result;try{for(const button of document.querySelectorAll('[data-subset]')){button.click();for(const option of document.querySelector('#kind').options){document.querySelector('#kind').value=option.value;document.querySelector('#kind').dispatchEvent(new Event('change'));if(document.querySelectorAll('#metrics tbody tr').length!==5)throw Error('arm rows');if(document.querySelectorAll('#milestones tbody tr').length!==5)throw Error('milestone rows');checks++;}}document.querySelector('[data-subset=all_endpoint]').click();document.querySelector('#kind').value='all';document.querySelector('#kind').dispatchEvent(new Event('change'));const d3=Array.from(document.querySelectorAll('#metrics tbody tr')).find(x=>x.cells[0].textContent.startsWith('D3_1B'));if(d3.cells[3].textContent!=='37.99')throw Error('D3 transition display');if(document.querySelectorAll('#pairs tbody tr').length!==4)throw Error('paired rows');if(!document.querySelector('h1').textContent.includes(String.fromCodePoint(33410,28857,21453,39304)))throw Error('Chinese title');result={passed:true,subset_task_type_states:checks,method:'Real headless Microsoft Edge file page; click/change events and exact cell check; no screenshot'}}catch(e){result={passed:false,error:e.message}}const p=document.createElement('pre');p.id='receipt';p.textContent=JSON.stringify(result);document.body.append(p)},20)</script>'''
    with tempfile.TemporaryDirectory(prefix='node-info-check-') as tmp:
        tmp=Path(tmp);test=tmp/'check.html';test.write_text(page.replace('</body>',injection+'</body>'),encoding='utf8')
        cmd=['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--disable-extensions','--user-data-dir='+str(tmp/'profile'),'--dump-dom','--virtual-time-budget=10000',test.as_uri()]
        run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        matches=re.findall(r'<pre id="receipt">(.*?)</pre>',run.stdout.decode('utf8',errors='replace'),re.S)
        assert matches,'No browser receipt';browser=json.loads(html.unescape(matches[-1]));assert browser['passed'],browser
    visual=json.loads((OUT/'visual_manifest.json').read_text(encoding='utf8'))
    assert visual['sha256']==hashlib.sha256(page.encode('utf8')).hexdigest()
    assert Path(visual['scratch_page']).read_bytes()==page.encode('utf8')
    result=dict(passed=True,independent_episode_recomputations=checked,metrics_checked=list(expected),source_line_hashes_checked=checked,
                utf8_checked=True,browser=browser,html_sha256=visual['sha256'],scope='Recorded outputs only, no model/environment rerun')
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
