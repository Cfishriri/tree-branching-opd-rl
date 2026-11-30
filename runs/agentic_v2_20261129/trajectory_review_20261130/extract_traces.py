"""Extract recorded ALFWorld paths, verify source rows, and render an offline viewer.

Run from any directory: python -X utf8 extract_traces.py
Only the review directory and ORCA_CHAT_SCRATCH_DIR are written.
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import uuid


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARMS = ["N_X", "T_rule", "H4", "D3_1B", "D_no_fork"]
BOUNDARY = ("本页仅浏览已保存的结果，不重跑环境或模型。分支动作是根到叶的完整路径；"
            "步骤编号是分支内局部步数，共享前缀会重复展示，不能相加当作新增预算。"
            "本地缺少 events.jsonl，因此不能重建全局执行时序、确切分叉时刻或控制器思维/理由。"
            "分支列表保留源文件顺序，该顺序不代表全局时间。")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract(source, specs):
    wanted = {(c["task_id"], c["seed"]) for c in specs}
    found = {}
    source_hash = hashlib.sha256()
    total = 0
    with source.open("rb") as f:
        for line_number, raw in enumerate(f, 1):
            source_hash.update(raw)
            total += 1
            row = json.loads(raw)
            pair = (row["task_id"], row["seed"])
            if pair not in wanted:
                continue
            key = (*pair, row["arm"])
            assert key not in found, f"Duplicate selected unit: {key}"
            for branch in row["branches"]:
                assert len(branch["steps"]) == len(branch["actions"]) + 1
                assert [s["t"] for s in branch["steps"]] == list(range(len(branch["steps"])))
            found[key] = {"source_line": line_number, "source_line_sha256": digest(raw),
                          "source_line_bytes": len(raw), "episode": row}
    cases = []
    for spec in specs:
        case = dict(spec)
        case["episodes"] = [found[(spec["task_id"], spec["seed"], arm)] for arm in ARMS]
        for side in ("left", "right"):
            preferred = spec[side]
            episode = found[(spec["task_id"], spec["seed"], preferred["arm"])]["episode"]
            assert preferred["branch_id"] in {b["branch_id"] for b in episode["branches"]}
        cases.append(case)
    return cases, source_hash.hexdigest(), total


def verify_saved(output, source):
    saved = json.loads(output.read_text(encoding="utf-8"))
    by_line = {r["source_line"]: r for c in saved["cases"] for r in c["episodes"]}
    checked = 0
    with source.open("rb") as f:
        for number, raw in enumerate(f, 1):
            if number not in by_line:
                continue
            item = by_line[number]
            assert digest(raw) == item["source_line_sha256"]
            assert json.loads(raw) == item["episode"], f"Row mismatch at line {number}"
            checked += 1
    assert checked == len(by_line)
    return checked


def markdown(data):
    lines = ["# Agentic V2：具体题目的分支轨迹", "", "工作日：2026-11-30（北京时间）。只读分析；没有启动实验。",
             "", BOUNDARY, "",
             "成功沿用原始 Y_commit / branch.y 标签；这不额外证明自然语言目标的所有子条件。",
             "每条原始 episode 完整保存在 selected_traces.json；HTML 可切换全部五臂和所有分支。", ""]
    for i, case in enumerate(data["cases"], 1):
        lines += [f"## {i}. {case['title']}", "", f"中文题意：{case['meaning']}",
                  f"任务：`{case['task_id']}`；seed=`{case['seed']}`。", "", case["summary"], "",
                  "| 臂 | 官方成功 | E | live / spec | P(replay) | invalid | fork / abandon | 分支数 | 源行 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for item in case["episodes"]:
            r = item["episode"]; c = r["cost"]
            lines.append(f"| {r['arm']} | {r['Y_commit']} | {c['E']} | {c['live_steps']} / {c['spec_steps']} | {c['P']} | {c['invalid_steps']} | {c['fork_count']} / {c['abandon_branch_count']} | {len(r['branches'])} | {item['source_line']} |")
        for side in ("left", "right"):
            pref = case[side]
            item = next(x for x in case["episodes"] if x["episode"]["arm"] == pref["arm"])
            row = item["episode"]
            b = next(x for x in row["branches"] if x["branch_id"] == pref["branch_id"])
            lines += ["", f"### 默认对比：{pref['arm']} / {b['branch_id']}", "",
                      f"原始结束标记 `{b['stop_reason']}`；y={b['y']}；committed={b['committed']}；路径长度={len(b['actions'])}。",
                      f"源文件第 {item['source_line']} 行；原始行 SHA-256：`{item['source_line_sha256']}`。",
                      "动作与观察全文请在 HTML 对应分支查看；原文未翻译或改写。"]
        lines += ["", "观察与边界：", ""] + [f"- {n}" for n in case.get("notes", [])] + [""]
    lines += ["## 抽取验收", "", "- 每条选中 episode 与对应源行 JSON 逐字段相等；原始行哈希包含原有换行字节。",
              "- 每个分支 steps 数量等于 actions 数量加一；t 从 0 连续到路径长度。",
              "- 输出 UTF-8；网页通过 textContent 展示动作与观察，保留换行和 `<` 等原始字符。",
              "- 源文件整文件 SHA-256、行号、unit_id、抽取检查结果见 manifest.json。",
              "- 验证状态 ANALYZED 表示记录分析，字节/字段匹配不等于重现模型或重跑环境。", ""]
    return "\n".join(lines)


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agentic V2 题目轨迹</title><style>
*{box-sizing:border-box}body{margin:0;padding:22px;background:var(--background,#fff);color:var(--foreground,#171717);font:14px/1.65 var(--font-sans,"Microsoft YaHei",sans-serif)}
h1{font-size:23px;margin:0 0 5px}h2{font-size:18px;margin:0 0 8px}h3{font-size:15px;margin:0}p{margin:8px 0}.subtitle,.hint{color:var(--muted-foreground,#60656e)}
.boundary{padding:12px 15px;border:1px solid var(--border,#ddd);border-radius:9px;background:var(--muted,#f5f5f5);color:var(--foreground,#171717);font-size:13px;margin:14px 0}
button,select{font:inherit;color:var(--foreground,#171717);background:var(--background,#fff);border:1px solid var(--input,#ccc);border-radius:6px;padding:7px 10px;cursor:pointer}button:hover{background:var(--accent,#e8edf5);color:var(--accent-foreground,#171717)}button[aria-selected=true]{background:var(--primary,#233b5c);color:var(--primary-foreground,#fff);border-color:var(--primary,#233b5c)}button:focus-visible,select:focus-visible{outline:2px solid var(--ring,#4b7ac0);outline-offset:2px}
.tabs{display:flex;flex-wrap:wrap;gap:7px;margin:18px 0}.task{overflow-wrap:anywhere;font-family:var(--font-mono,monospace);font-size:12px}.summary{padding:14px 0}.notes{margin:10px 0;padding-left:21px}
.compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.panel{min-width:0;border:1px solid var(--border,#ddd);border-radius:10px;background:var(--card,#fff);color:var(--card-foreground,#171717);overflow:hidden}.controls{padding:13px;border-bottom:1px solid var(--border,#ddd)}.controlrow{display:flex;align-items:center;gap:8px;margin:8px 0;flex-wrap:wrap}.controlrow label{font-weight:600}.branchselect{max-width:100%;width:100%;font-family:var(--font-mono,monospace);font-size:12px}.stats{font-size:12px;line-height:1.9}.badge{display:inline-block;border:1px solid var(--border,#ddd);border-radius:5px;padding:0 6px;margin-right:5px}.success{border-color:var(--chart-2,#22805b);font-weight:700}.fail{border-color:var(--destructive,#b72d2d)}
.tablewrap{overflow:auto;max-height:720px}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:12px}th,td{padding:9px 8px;vertical-align:top;border-bottom:1px solid var(--border,#ddd);text-align:left}th{position:sticky;top:0;background:var(--muted,#f5f5f5);color:var(--foreground,#171717);z-index:1}th:first-child{width:45px}th:nth-child(2){width:31%}.action,.obs{white-space:pre-wrap;overflow-wrap:anywhere}.action{font-family:var(--font-mono,monospace)}details{margin-top:6px;color:var(--muted-foreground,#60656e)}details pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11px/1.5 var(--font-mono,monospace)}.stepflags{font-size:10px;color:var(--muted-foreground,#60656e)}tr.keyStep td{background:var(--accent,#eef3fa);color:var(--accent-foreground,#171717)}.jumps{display:flex;gap:5px;flex-wrap:wrap;margin-top:8px}.jumps button{font-size:12px;padding:3px 7px}footer{font-size:12px;color:var(--muted-foreground,#60656e);margin-top:16px}#error{white-space:pre-wrap} @media(max-width:850px){body{padding:14px}.compare{grid-template-columns:1fr}.tablewrap{max-height:560px}}
</style></head><body><h1>Agentic V2：逐题看动作与观察</h1>
<div class="subtitle">确认集 · 已保存轨迹 · 2026-11-30 · 可切换全部五臂与所有分支</div>
<div class="boundary" id="boundary"></div><nav class="tabs" id="tabs" aria-label="案例"></nav>
<main id="content"><p>正在解压本地轨迹数据……</p></main><p id="error" role="alert"></p>
<footer>原始记录含完整英文动作与环境观察；中文题意与诊断属于人工整理。成功标签沿用原始记录，不额外证明自然语言目标全部子条件。分支列表顺序不代表全局执行时序。页面全部离线，无外部资源或网络请求。</footer>
<script id="payload" type="application/octet-stream">__PAYLOAD__</script><script>
"use strict";let DATA;const ARMS=["N_X","T_rule","H4","D3_1B","D_no_fork"];
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=String(text);if(cls)x.className=cls;return x}
function stat(parent,label,value){parent.append(el('span',label+' '+value,'badge'))}
function panel(c,side){const pref=c[side],box=el('section',undefined,'panel'),controls=el('div',undefined,'controls');box.append(controls);controls.append(el('h3',side==='left'?'轨迹 A':'轨迹 B'));const armrow=el('div',undefined,'controlrow'),asel=el('select');asel.setAttribute('aria-label',(side==='left'?'A':'B')+' 实验臂');ARMS.forEach(a=>{const o=el('option',a);o.value=a;asel.append(o)});asel.value=pref.arm;armrow.append(el('label','实验臂'),asel);controls.append(armrow);const meta=el('div',undefined,'stats'),blabel=el('label','分支（源文件顺序；局部完整路径）'),bsel=el('select',undefined,'branchselect'),bmeta=el('div',undefined,'stats'),source=el('details');bsel.setAttribute('aria-label',(side==='left'?'A':'B')+' 分支');source.append(el('summary','源行与标识'));const jumps=el('div',undefined,'jumps');controls.append(meta,blabel,bsel,bmeta,source,jumps);const wrap=el('div',undefined,'tablewrap');box.append(wrap);let item;
function renderBranch(){const r=item.episode,b=r.branches.find(x=>x.branch_id===bsel.value),key=(c.key_steps||[]).find(x=>x.arm===r.arm&&x.branch_id===b.branch_id),keySteps=key?key.steps:[];jumps.replaceChildren();bmeta.replaceChildren();stat(bmeta,'局部动作数',b.actions.length);stat(bmeta,'结束',b.stop_reason);stat(bmeta,'status',b.status);const outcome=el('span',b.y?'分支成功 (y=1)':b.stop_reason==='abandon_branch'?'弃枝 (y=0)':'未成功 (y=0)','badge '+(b.y?'success':'fail'));bmeta.append(outcome);if(b.committed)bmeta.append(el('span','已提交','badge'));source.replaceChildren(el('summary','源行与标识'),el('div','episodes.jsonl 第 '+item.source_line+' 行'),el('div','unit_id: '+r.unit_id,'task'),el('div','branch_id: '+b.branch_id,'task'),el('div','原始行 SHA-256: '+item.source_line_sha256,'task'));const t=el('table'),thead=el('thead'),hr=el('tr');['局部步','执行动作','执行后的环境观察（原文）'].forEach(s=>hr.append(el('th',s)));thead.append(hr);t.append(thead);const tb=el('tbody');b.steps.forEach((s,i)=>{const tr=el('tr');tr.dataset.localStep=i;if(keySteps.includes(i))tr.className='keyStep';tr.append(el('td',i));tr.append(el('td',i===0?'初始观察（未执行动作）':b.actions[i-1],'action'));const td=el('td');td.append(el('div',s.obs,'obs'));const flags=['raw_env_done','done','local_step_limit_reached'].filter(k=>s[k]);if(flags.length)td.append(el('div',flags.join(' · '),'stepflags'));const d=el('details');d.append(el('summary','当时可用动作 ('+s.admissible.length+')'),el('pre',s.admissible.join('\n')));td.append(d);tr.append(td);tb.append(tr)});t.append(tb);wrap.replaceChildren(t);wrap.scrollTop=0;keySteps.forEach(n=>{const jump=el('button','跳到关键步 '+n);jump.addEventListener('click',()=>{const target=tb.querySelector('[data-local-step="'+n+'"]');wrap.scrollTop+=target.getBoundingClientRect().top-wrap.getBoundingClientRect().top-thead.getBoundingClientRect().height-8});jumps.append(jump)})}
function renderArm(){item=c.episodes.find(x=>x.episode.arm===asel.value);const r=item.episode,k=r.cost;meta.replaceChildren();stat(meta,'官方成功',r.Y_commit);stat(meta,'E',k.E);stat(meta,'live/spec',k.live_steps+'/'+k.spec_steps);stat(meta,'P(replay)',k.P);stat(meta,'invalid',k.invalid_steps);stat(meta,'fork/abandon',k.fork_count+'/'+k.abandon_branch_count);stat(meta,'分支数',r.branches.length);bsel.replaceChildren();r.branches.forEach((b,i)=>{const o=el('option',(i+1)+'. '+b.branch_id+' | '+b.actions.length+'步 | '+b.stop_reason+(b.y?' | 成功':'')+(b.committed?' | 提交':''));o.value=b.branch_id;bsel.append(o)});bsel.value=asel.value===pref.arm?pref.branch_id:r.committed_branch;if(!bsel.value)bsel.value=r.branches[0].branch_id;renderBranch()}
asel.addEventListener('change',renderArm);bsel.addEventListener('change',renderBranch);renderArm();return box}
function showCase(index){const c=DATA.cases[index];document.querySelectorAll('#tabs button').forEach((b,i)=>b.setAttribute('aria-selected',i===index));const m=document.getElementById('content'),summary=el('section',undefined,'summary');summary.append(el('h2',c.title),el('p','中文题意：'+c.meaning),el('div',c.task_id+' | seed '+c.seed,'task'),el('p',c.summary));const ul=el('ul',undefined,'notes');c.notes.forEach(n=>ul.append(el('li',n)));summary.append(ul);const compare=el('div',undefined,'compare');compare.append(panel(c,'left'),panel(c,'right'));m.replaceChildren(summary,compare)}
(async()=>{const raw=Uint8Array.from(atob(document.getElementById('payload').textContent.trim()),c=>c.charCodeAt(0));const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));DATA=JSON.parse(await new Response(stream).text());document.getElementById('boundary').textContent=DATA.boundary;DATA.cases.forEach((c,i)=>{const b=el('button',(i+1)+'. '+c.short_title);b.setAttribute('aria-selected',false);b.addEventListener('click',()=>showCase(i));document.getElementById('tabs').append(b)});showCase(0);window.TRACE_DATA=DATA;window.TRACE_READY=true})().catch(e=>{document.getElementById('error').textContent='本地页面解码失败：'+e.message+'。可用现代 Chrome/Edge 打开，或查阅同目录 selected_traces.json。'});
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=HERE / "case_spec.json")
    args = parser.parse_args()
    specs = json.loads(args.spec.read_text(encoding="utf-8"))
    source = ROOT / "runs/agentic_v2_20261129/results_dev_dual_v2_20261130/confirm_v2/episodes.jsonl"
    cases, sha, source_rows = extract(source, specs)
    data = {"date": "2026-11-30", "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "source_sha256": sha, "boundary": BOUNDARY, "cases": cases}
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    selected = HERE / "selected_traces.json"
    selected.write_bytes(encoded)
    checked = verify_saved(selected, source)
    assert file_digest(source) == sha, "Source file changed while extracting"
    payload = base64.b64encode(gzip.compress(encoded, mtime=0)).decode("ascii")
    html = HTML.replace("__PAYLOAD__", payload).encode("utf-8")
    assert len(html) < 512 * 1024, f"Inline page exceeds 512 KiB: {len(html)}"
    assert b"100vh" not in html
    page = HERE / "trace_browser.html"
    page.write_bytes(html)
    (HERE / "CASES.md").write_text(markdown(data), encoding="utf-8")
    scratch_page = None
    scratch = os.environ.get("ORCA_CHAT_SCRATCH_DIR")
    if scratch:
        scratch_page = Path(scratch) / f"v2-traces-20261130-{uuid.uuid4().hex[:8]}.html"
        scratch_page.write_bytes(html)
    manifest = {"date": "2026-11-30", "timezone": "Asia/Shanghai",
                "origin_skill": "academic-research-suite/experiment-agent",
                "mode": "validate", "verification": "ANALYZED",
                "scope": "Read-only extraction of recorded confirmation episodes; no model/environment rerun",
                "source": data["source"], "source_sha256": sha, "source_rows": source_rows,
                "selected_cases": len(cases), "selected_episodes": checked,
                "selected_sha256": digest(encoded), "html_sha256": digest(html), "html_bytes": len(html),
                "scratch_page": str(scratch_page) if scratch_page else None,
                "checks": {"source_unchanged": True, "selected_row_structural_equality": True,
                           "raw_line_hash_match": True, "actions_steps_alignment": True,
                           "local_t_contiguous": True, "utf8": True, "html_under_512KiB": True},
                "units": [{"case": c["short_title"], "arm": x["episode"]["arm"],
                           "unit_id": x["episode"]["unit_id"], "source_line": x["source_line"],
                           "source_line_sha256": x["source_line_sha256"]} for c in cases for x in c["episodes"]]}
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("selected_cases", "selected_episodes", "html_bytes", "scratch_page")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
