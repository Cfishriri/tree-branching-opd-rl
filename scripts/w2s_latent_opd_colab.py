"""Colab-only Stage 1a runner. No SSH, NVML, shared-cluster locks or server queue."""
import argparse
from dataclasses import asdict, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SESSION_START = time.monotonic()
REPO = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(REPO))

from w2s.latent_opd import assets, eval_runner as ev, runtime_data as rd
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.colab_train import Session
from w2s.latent_opd.spec import MODELS, Protocol, fingerprint


MODEL_REVS = dict(qwen4='9e1b55c76f4b5bf0d14d37da8010110060f512e0',
                  qwen17='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
                  r1_15='530ca3e1ad39d440e182c2e4317aa40f012512fa',
                  justrl='0637e4096c789c67f9eecbe8355e0bdeddede1c2')
PARQUET = 'data/train-00000-of-00001.parquet'
DATA = {
    'skywork': ('Skywork/Skywork-OR1-RL-Data', '1cdedc52e0e2db85fdf252f9be682e63a5a38c33',
                'data/math-00000-of-00001.parquet'),
    'aime24': ('Maxwell-Jia/AIME_2024', '8d88b2876a82a080e2f172cc9b25d0d9d2cb4792', 'aime_2024_problems.parquet'),
    'aime25': ('yentinglin/aime_2025', '6f71d77b0b89b9dabe07ab466c51df33f514df7f',
               'data/train-00000-of-00001-243207c6c994e1bd.parquet'),
    'aime26': ('MathArena/aime_2026', 'd61f486805306e6e6b5913504c07763a99e1b112', PARQUET),
    'hmmt_nov25': ('MathArena/hmmt_nov_2025', '118dbfb45c4c9467c672268ed55166642897aa46', PARQUET),
    'hmmt_feb26': ('MathArena/hmmt_feb_2026', '589a53fe152febc0f4f99f3e561007bf8da8e664', PARQUET),
}
TASKS = ('S0.4.eval', 'D0.early', 'L0.early', 'D0.end', 'L0.end')


def select_shard_blocks(blocks, shard_index, shard_count):
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError('shard must be zero-based k/n')
    return tuple(blocks)[shard_index::shard_count]


def _paths(args):
    from huggingface_hub import snapshot_download
    keys = [args.model] if args.command == 'eval' else [args.model, 'r1_15', 'justrl']
    return {k: snapshot_download(MODELS[k].repo, revision=MODEL_REVS[k], cache_dir=str(args.local_cache),
                                 allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model'])
            for k in keys}


def spaces(model, paths):
    from w2s.latent_opd.worker_entry import _space
    s, t, u = [_space(k, {'models': paths}) for k in (model, 'r1_15', 'justrl')]
    s.mapping_to(t)
    if t.actions != u.actions or t.by_id != u.by_id or t.tokenizer.chat_template != u.tokenizer.chat_template:
        raise ValueError('teacher tokenizer mismatch')
    return s, t


def prepare(root, work, args, paths, identity):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from w2s.latent_opd.colab_train import publish_tree, copy_verified
    from w2s.latent_opd.grade import audit_gold_panels
    from w2s.latent_opd.tokens import render, common_boundaries
    student, teacher = spaces(args.model, paths)
    if rd.verified(root, 'data'):
        return

    def validate(text):
        q, t = render(student, text), render(teacher, text)
        common_boundaries(q, t)
        if max(len(q.ids), len(t.ids)) > Protocol.prompt_cap:
            raise ValueError('prompt too long')

    def rows(name):
        repo, revision, file = DATA[name]
        path = hf_hub_download(repo, file, repo_type='dataset', revision=revision, cache_dir=str(args.local_cache))
        return pq.read_table(path, columns=['prompt'] if name == 'skywork' else None).to_pylist()

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        publish_file(stage/'run.json', identity)
        panels, golds = {}, {}
        for k in assets.PANEL_SIZES:
            records = []
            for i, x in enumerate(rows(k)):
                idx = x.get('problem_idx', i)
                qid = {'hmmt_feb26': f'hmmt26:{idx}', 'hmmt_nov25': f'hmmt_nov25-{idx}'}.get(k, f'{k}:{idx}')
                text = (x.get('problem') or x['Problem']).strip()
                validate(text)
                records.append(dict(id=qid, text=text, gold=str(x['Answer'] if 'Answer' in x else x['answer']).strip()))
            panels[k] = str(stage/(k+'.json'))
            golds[k] = [r['gold'] for r in records]
            publish_file(panels[k], records)
        print('Gold audit:', audit_gold_panels(golds), flush=True)
        train, seen = [], set()
        raw = rows('skywork')
        if len(raw) != 105055:
            raise ValueError('unexpected Skywork revision')
        for x in raw:
            turns = x['prompt']
            if len(turns) != 1 or turns[0]['role'] != 'user':
                continue
            text = turns[0]['content'].strip()
            try:
                uid = hashlib.sha256(assets.normalized(text).encode()).hexdigest()
                if uid in seen:
                    continue
                row = assets._blind(dict(id=uid, text=text))
                validate(text)
            except ValueError:
                continue
            seen.add(uid)
            train.append(row)
        publish_file(stage/'sky.json', sorted(train, key=lambda x: x['id']))
        rd.prepare(stage, dict(panels=panels, skywork=stage/'sky.json', revisions=identity['data']))
        publish_tree(stage/'inputs', root/'inputs')
        for key in ('run.json', 'receipts/data.json'):
            copy_verified(stage/key, root/key)
        if not rd.verified(root, 'data'):
            raise ValueError('incomplete Drive inputs')


def _engine(paths, model, *, evaluation=False, eager=False, snapshot=None, identity=None):
    import vllm
    from vllm.sampling_params import RequestOutputKind
    from transformers import AutoConfig
    from w2s.latent_opd import policy_export as pe, workers
    from w2s.latent_opd.worker_entry import _space
    from w2s.latent_opd.tokens import render
    if vllm.__version__ != '0.11.0' or os.environ['VLLM_USE_FLASHINFER_SAMPLER'] != '0':
        raise ValueError('wrong vLLM contract')
    space = _space(model, {'models': paths})
    cap = Protocol.eval_cap if evaluation else Protocol.response_cap
    llm = vllm.LLM(model=paths[model], dtype='bfloat16', tensor_parallel_size=1, generation_config='vllm',
                   enable_prefix_caching=False, max_model_len=36864 if evaluation else 3072,
                   max_num_seqs=128, max_num_batched_tokens=4096, enable_chunked_prefill=True,
                   enforce_eager=eager if evaluation else True, gpu_memory_utilization=.90 if evaluation else .82,
                   trust_remote_code=False)
    if snapshot:
        cfg = AutoConfig.from_pretrained(paths[model], local_files_only=True, trust_remote_code=False)
        pe.apply_snapshot(llm, Path(snapshot), cfg, pe.Version(**identity))

    def generate(rows):
        prompts = [list(render(space, r['text'], protocol=Protocol()).ids) for r in rows]
        if any(len(p) > Protocol.prompt_cap for p in prompts):
            raise ValueError('generation exceeds context')
        engine, pending = llm.llm_engine, {}
        start = time.monotonic()
        for i, (row, ids) in enumerate(zip(rows, prompts, strict=True)):
            sampling = vllm.SamplingParams(temperature=.7 if evaluation else 1., top_p=.95 if evaluation else 1.,
                                           top_k=-1, max_tokens=cap, seed=row['seed'], detokenize=False,
                                           stop_token_ids=[space.model.eos], allowed_token_ids=list(space.actions),
                                           output_kind=RequestOutputKind.FINAL_ONLY)
            key = f"{row.get('panel','train')}:{row.get('id',row.get('qid'))}:{row['rep']}"
            if key in pending:
                raise ValueError('duplicate request')
            pending[key] = i
            engine.add_request(key, vllm.TokensPrompt(prompt_token_ids=ids), sampling)
        output = [None]*len(rows)
        while engine.has_unfinished_requests():
            for result in engine.step():
                if result.finished:
                    idx = pending.pop(result.request_id)
                    if list(result.prompt_token_ids) != prompts[idx]:
                        raise ValueError('prompt mismatch')
                    answer, = result.outputs
                    output[idx] = dict(**rows[idx], token_ids=list(answer.token_ids), finish_reason=answer.finish_reason)
        if pending:
            raise ValueError('missing request')
        workers.validate_outputs(rows, output, space, cap)
        if evaluation:
            elapsed = (time.monotonic()-start)/len(rows)
            for item in output:
                item.pop('text')
                item['seconds'] = elapsed
        return output

    return generate, space


def _sample_child(path):
    import torch
    job = read_json(path)
    generate, _ = _engine(job['paths'], job['model'], snapshot=job['snapshot'], identity=job['version'])
    rows = generate(job['requests'])
    publish_file(path.parent/'result.json', dict(rows=rows, version=job['version'],
                                                 peak=torch.cuda.max_memory_reserved()))


def sample(work, paths, model, snapshot, version, wanted):
    # exec, never fork a CUDA context. No engine survives the process boundary.
    with tempfile.TemporaryDirectory(dir=work) as name:
        job = Path(name)/'request.json'
        identity = asdict(version) if version else None
        publish_file(job, dict(paths=paths, model=model, snapshot=str(snapshot) if snapshot else None,
                               version=identity, requests=wanted))
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '_sample', str(job)],
                       check=True, env=ev.build_worker_env(work, 'rollout', base={k: v for k, v in os.environ.items()
                           if k not in ('HF_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN')}), start_new_session=True)
        result = read_json(job.parent/'result.json')
        if result['version'] != identity:
            raise ValueError('wrong rollout identity')
        return result['rows'], result['peak']


def _models(model, paths):
    import torch
    from transformers import AutoModelForCausalLM
    from w2s.latent_opd import student, workers

    def load(key, trainable=False):
        hf = AutoModelForCausalLM.from_pretrained(paths[key], local_files_only=True, trust_remote_code=False,
                 torch_dtype=torch.float32 if trainable else torch.bfloat16, attn_implementation='sdpa')
        if trainable:
            hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        hf.train(trainable).requires_grad_(trainable)
        return student.ControlledModel(hf, bf16_autocast=trainable).to('cuda')

    return workers.Models(load(model, True), load(model), load('justrl'), load('r1_15'), *spaces(model, paths))


def wave0(root, work, paths, model, backend=None):
    import torch
    from w2s.latent_opd import workers
    from w2s.latent_opd.colab_train import copy_verified
    from w2s.latent_opd.colab_fidelity import fidelity
    with tempfile.TemporaryDirectory(dir=work) as name:
        stage = Path(name)
        copy_verified(root/'run.json', stage/'run.json')
        if not rd.verified(root, 'cal4'):
            wanted = workers.requests(read_json(root/'inputs/calibration.json'), 0, Protocol(), calibration=True)
            rows, peak = sample(work, paths, model, None, None, wanted)
            print('Calibration sampler peak bytes:', peak)
            publish_file(stage/'cal4.json', rows)
            copy_verified(stage/'cal4.json', root/'cal4.json')
            rd.receipt(root, 'cal4', [root/'cal4.json'])
        if backend:
            backend.publish(root/'cal4.json')
            backend.publish(root/'receipts/cal4.json', kind='receipt')
        rows = read_json(root/'cal4.json')
        models = _models(model, paths)
        if not rd.verified(root, 'plan4'):
            workers.wave_plan(stage, models, rows)
            copy_verified(stage/'plan4.json', root/'plan4.json')
            rd.receipt(root, 'plan4', [root/'plan4.json'])
        if backend:
            backend.publish(root/'plan4.json')
            backend.publish(root/'receipts/plan4.json', kind='receipt')
        doc = read_json(root/'plan4.json')
        if doc['calibration_id'] != fingerprint('calibration', rows):
            raise ValueError('wrong calibration identity')
        plan = torch.tensor(doc['plan'], dtype=torch.float64)
        if not rd.verified(root, 'scale4'):
            workers.calibrate(stage, models, rows, plan)
            copy_verified(stage/'scale4.json', root/'scale4.json')
            rd.receipt(root, 'scale4', [root/'scale4.json'])
        if backend:
            backend.publish(root/'scale4.json')
            backend.publish(root/'receipts/scale4.json', kind='receipt')
        if not rd.verified(root, 'fidelity'):
            fidelity(stage, models, rows, plan, doc, read_json(root/'scale4.json'))
            files = [root/('fidelity.'+suffix) for suffix in ('json', 'md')]
            for path in files:
                copy_verified(stage/path.name, path)
            rd.receipt(root, 'fidelity', files)
        if backend:
            for path in [root/'fidelity.json', root/'fidelity.md']:
                backend.publish(path)
            backend.publish(root/'receipts/fidelity.json', kind='receipt')


def evaluate(root, task, shard, session, engine, backend=None):
    def sync(path):
        if backend:
            backend.publish(path, kind='evaluation')

    from w2s.latent_opd.grade import grade, SymbolicJudge
    full = rd.eval_manifest(root, task, Protocol())
    index, count = map(int, shard.split('/'))
    blocks = select_shard_blocks(full.blocks, index, count)
    if not blocks:
        return True
    manifest = replace(full, blocks=blocks)
    directory = root/'evaluation'/task
    # Only the single report writer merges marks. Block files have shard-independent lineage.
    logs = directory if count == 1 else directory/'shards'/f'{index}-of-{count}'
    panels = read_json(root/'inputs/panels.json')
    texts = {(k, r['id']): r for k, rows in panels.items() for r in rows}
    marks = ev.reconcile_marks(directory, manifest)
    if backend:
        # Repair a white Drive commit interrupted before its HF mirror completed.
        for block in blocks:
            for stage in ('generated', 'graded'):
                path = ev._path(directory, manifest, block, stage)
                if block.key in marks[stage] and path.relative_to(root).as_posix() not in backend.restored:
                    sync(path)
        backend.progress(completed_blocks=len(marks['graded']), total_blocks=len(blocks))
    sampler, seconds = None, 0.
    with SymbolicJudge() as judge:
        for block in blocks:
            if block.key in marks['graded']:
                continue
            reason = session.reason(seconds, evaluation=True)
            if reason:
                publish_file(logs/'marks.json', marks)
                sync(logs/'marks.json')
                result = session.handoff(logs, reason, len(marks['graded']), len(blocks))
                sync(logs/'session_handoff.json')
                return result
            start = time.monotonic()
            if sampler is None:
                sampler, space = engine(full)
            if block.key not in marks['generated']:
                requests = [dict(**asdict(r), text=texts[r.panel, r.qid]['text']) for r in block.requests]
                ev.write_block(directory, manifest, block, 'generated', sampler(requests))
                sync(ev._path(directory, manifest, block, 'generated'))
                marks['generated'].append(block.key)
            rows = read_json(ev._path(directory, manifest, block, 'generated'))['records']
            grades = []
            for r, row in zip(block.requests, rows, strict=True):
                cut = row['finish_reason'] == 'length'
                ids = row['token_ids']
                space.text_positions(ids)
                answer = space.tokenizer.decode(ids[:-1] if ids[-1] == space.model.eos else ids,
                                                skip_special_tokens=False)
                result = grade(answer, texts[r.panel, r.qid]['gold'], truncated=cut, judge=judge,
                               contest='aime' if r.panel.startswith('aime') else 'hmmt')
                grades.append(dict(**asdict(r), correct=result.strict_score, format_error=result.format_error,
                                   truncated=cut, length=len(ids), reason=result.reason))
            ev.write_block(directory, manifest, block, 'graded', grades)
            sync(ev._path(directory, manifest, block, 'graded'))
            marks['graded'].append(block.key)
            seconds = time.monotonic()-start
            publish_file(logs/'marks.json', marks)
            sync(logs/'marks.json')
            if backend:
                backend.progress(completed_blocks=len(marks['graded']), total_blocks=len(blocks),
                                 step_seconds=seconds, sync_state='verified')
            print(task, shard, len(marks['graded']), '/', len(blocks), 'seconds', seconds, flush=True)
    publish_file(logs/'marks.json', marks)
    publish_file(logs/'session_handoff.json', dict(resume_required=False, completed_step=len(blocks)))
    sync(logs/'marks.json')
    sync(logs/'session_handoff.json')
    if backend:
        backend.progress(completed_blocks=len(blocks), total_blocks=len(blocks), sync_state='verified')
    return True


def _outcomes(root, task):
    from w2s.latent_opd.report import Outcome
    manifest = rd.eval_manifest(root, task, Protocol())
    directory = root/'evaluation'/task
    marks = ev.reconcile_marks(directory, manifest)
    if len(marks['graded']) != len(manifest.blocks):
        raise ValueError(f'incomplete {task}: {len(marks["graded"])}/{len(manifest.blocks)}')
    ev.mark_exported(directory, manifest)
    publish_file(directory/'marks.json', ev.reconcile_marks(directory, manifest))
    results = {}
    for block in manifest.blocks:
        rows = read_json(ev._path(directory, manifest, block, 'graded'))['records']
        for r, row in zip(block.requests, rows, strict=True):
            results[r] = Outcome(row['correct'], row['truncated'], row['format_error'], row['length'])
    return results


def report(root, extra, horizon):
    from w2s.latent_opd import report as stats, dynamic_ot
    ledger = assets.panel_ledger(read_json(root/'inputs/ids.json'))
    roots = [root, *extra]
    if len(roots) not in (1, 3) or len({p.resolve() for p in roots}) != len(roots):
        raise ValueError('provide either Pair 0 or three distinct pair directories')
    suffix = '.end' if horizon == 300 else '.early'
    pairs = [[_outcomes(p, arm+suffix) for arm in rd.ARMS] for p in roots]
    out = root/'reports'/str(horizon)
    if horizon == 300:
        stats.publish_report(out, stats.paired_report(ledger, pairs))
    else:
        expected = [r for r in ledger.main if r.rep < 16]
        if any(set(side) != set(expected) for pair in pairs for side in pair):
            raise ValueError('wrong early panel')
        early = stats._panel(expected, pairs, 10000, 20261216)
        publish_file(out/'early.json', early)
        publish_file(out/'early.md', f"# AIME @16, step 100\n\nL - D: {early['delta']:.3%}; 95% CI {early['ci95']}\n")
    for source in ('fixed_cal', 'on_policy'):
        records = [[read_json(root/arm/'audit'/f'{source}-{i}.json') for i in Protocol.dynamic_ot_steps
                    if i <= horizon] for arm in rd.ARMS]
        dynamic_ot.publish_dynamic_ot(out/source, dynamic_ot.compare_dynamic_ot(*records, trajectory_source=source))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('prepare', 'wave0', 'smoke', 'train', 'eval', 'report'))
    p.add_argument('--drive-dir', required=True, type=Path)
    p.add_argument('--local-cache', type=Path, default=Path('/content/hf_cache'))
    p.add_argument('--work', type=Path, default=Path('/content/work'))
    p.add_argument('--model', choices=['qwen4', 'qwen17'], default='qwen4')
    p.add_argument('--arm', choices=rd.ARMS)
    p.add_argument('--steps', type=int, choices=[100, 300], default=300)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--save-every-minutes', type=float, default=90.)
    p.add_argument('--storage-backend', choices=('drive', 'hf-mirror', 'hf-nvme'), default='drive')
    p.add_argument('--hf-repo-id', default=os.getenv('HF_REPO_ID'))
    p.add_argument('--hf-repo-type', choices=['dataset', 'model'], default=os.getenv('HF_REPO_TYPE'))
    p.add_argument('--durable-every', type=int, default=50)
    p.add_argument('--account-alias')
    p.add_argument('--worker-id')
    p.add_argument('--warranty-end')
    p.add_argument('--max-wall-hours', type=float, default=22.5)
    p.add_argument('--wall-reserve-minutes', type=float, default=30.)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--task', choices=TASKS)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--enforce-eager', action='store_true')
    p.add_argument('--selection', choices=('jsd', 'fixed'), default='jsd')
    p.add_argument('--dynamic-align-rho', type=float, default=None)
    p.add_argument('--dynamic-align-probe-q', type=int, default=8)
    p.add_argument('--dynamic-align-anchor-steps', default='1,50,100')
    p.add_argument('--extra-pair-dir', type=Path, action='append', default=[])
    return p


def main(argv=None, *, worker=None, store=None):
    args = parser().parse_args(argv)
    from functools import partial
    from w2s.latent_opd.colab_train import Session, train
    if args.command == 'train' and not args.arm or args.command == 'eval' and not args.task:
        raise ValueError('train requires --arm and eval requires --task')
    session = Session(args.max_wall_hours, args.wall_reserve_minutes, start=SESSION_START)
    if args.command in ('train', 'eval'):
        session.install()
    root, work = args.drive_dir.resolve(), args.work.resolve()/args.model
    if work == root or work in root.parents or root in work.parents:
        raise ValueError('NVMe work and Drive publication must be separate')
    if args.storage_backend == 'hf-nvme':
        content = Path('/content').resolve()
        os.environ.update(HF_HOME='/content/hf_cache', HF_XET_CACHE='/content/hf_cache/xet', TMPDIR='/content')
        for path in (root, work, args.local_cache.resolve()):
            if content not in path.parents or content/'drive' in (path, *path.parents):
                raise ValueError('hf-nvme requires local /content paths, never Drive')
    work.mkdir(parents=True, exist_ok=True)
    backend = None
    if worker:
        session.operator_reason = worker.reason
        session.argv = ['python', 'scripts/w2s_colab_bootstrap.py']
    if args.warranty_end:
        from colab_hub.models import timestamp
        session.warranty_end = timestamp(args.warranty_end).timestamp()
    if args.storage_backend != 'drive':
        from colab_hub.adapters.w2s_latent_opd import build_backend, hydrate
        if not args.hf_repo_id:
            raise ValueError('--hf-repo-id is required for HF persistence')
        backend = build_backend(args.storage_backend, root=root, hf_repo_id=args.hf_repo_id, hf_repo_type=args.hf_repo_type,
                                worker=worker, store=store, scratch=work)
        if not worker:
            backend.manual_worker_id = args.worker_id or backend.manual_worker_id
            backend.manual_state.update(account_alias=args.account_alias, run_id=root.name, command=args.command,
                                        arm=args.arm, task=args.task, shard=args.shard)
            managed = backend.hf.state(backend.hf.head()) or {}
            if any(t['run_id'] == root.name for t in managed.get('tasks', {}).values()):
                raise ValueError('managed runs require the automatic queue bootstrap')
        hydrate(backend, args)
    revisions = {k: MODEL_REVS[k] for k in (args.model, 'r1_15', 'justrl')}
    code = fingerprint('colab-source', {p.name: rd.sha(p) for p in [Path(__file__),
                       *(REPO/'w2s/latent_opd').glob('*.py')]})
    contract = dict(model=args.model, models=revisions, data={k: v[1] for k,v in DATA.items()},
                    protocol=asdict(Protocol()), code=code)
    identity = dict(run_id=root.name, manifest_id=fingerprint('colab', contract), **contract)
    if (root/'run.json').exists() and fingerprint('run', read_json(root/'run.json')) != fingerprint('run', identity):
        raise ValueError('Drive run identity mismatch; check model, source code and revision')
    if args.command != 'prepare' and not rd.verified(root, 'data'):
        raise ValueError('prepare shared inputs first')
    if args.command == 'report':
        result = report(root, args.extra_pair_dir, args.steps)
        if backend:
            backend.publish(root/'reports'/str(args.steps), kind='report')
        return result
    paths = _paths(args)
    if args.command == 'prepare':
        result = prepare(root, work, args, paths, identity)
        if backend:
            for path in (root/'run.json', root/'inputs', root/'receipts/data.json'):
                backend.publish(path, kind='inputs')
        return result
    env = ev.build_worker_env(work, args.command)
    if backend:
        env.pop('HF_HUB_OFFLINE', None)  # only rollout subprocesses are offline
    os.environ.update(env)
    if args.command == 'wave0':
        return wave0(root, work, paths, args.model, backend)
    if args.command == 'eval':
        def engine(manifest):
            snap = None if args.task == 'S0.4.eval' else root/'exports'/manifest.weights
            version = read_json(snap/'manifest.json')['identity'] if snap else None
            return _engine(paths, args.model, evaluation=True, eager=args.enforce_eager,
                           snapshot=snap, identity=version)
        return evaluate(root, args.task, args.shard, session, engine, backend)
    smoke = args.command == 'smoke'
    if smoke:
        from w2s.latent_opd.colab_train import copy_verified
        source = root
        root = root/'smoke'/str(time.time_ns())
        for file in ('run.json', 'inputs/split.json', 'inputs/order0.json'):
            copy_verified(source/file, root/file)
    anchors = tuple(int(x) for x in args.dynamic_align_anchor_steps.split(',') if x.strip())
    return train(root, work, 'L0' if smoke else args.arm, _models(args.model, paths),
                 partial(sample, work, paths, args.model), session, steps=2 if smoke else args.steps,
                 resume=args.resume, model_id=revisions, code_sha=code, save_every=args.save_every,
                 save_minutes=args.save_every_minutes, smoke=smoke, storage_backend=backend,
                 durable_every=args.durable_every, account_alias=args.account_alias, worker_id=args.worker_id,
                 warranty_end=args.warranty_end, selection=args.selection,
                 dynamic_align_rho=args.dynamic_align_rho, dynamic_align_probe_q=args.dynamic_align_probe_q,
                 dynamic_align_anchor_steps=anchors)


if __name__ == '__main__':
    if sys.argv[1:2] == ['_sample']:
        _sample_child(Path(sys.argv[2]))
    else:
        try:
            main()
        except Exception as exc:
            if not (os.environ.get('HF_TOKEN') or os.environ.get('GH_TOKEN')):
                raise
            from colab_hub.models import redact
            raise SystemExit(redact(f'{type(exc).__name__}: {exc}')) from None
