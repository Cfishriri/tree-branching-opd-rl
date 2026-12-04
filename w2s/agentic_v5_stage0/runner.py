import argparse
from collections import Counter
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import traceback
from types import SimpleNamespace

from .handoff import acquire_pair
from .roster import CHECKSUMS, ROOT, SEED, digest, encode, file_sha, h, list_sha, require, verify_game, write_json

BEIJING = timezone(timedelta(hours=8))
POLICY = dict(auto_stage1=False, retry=False, auto_extend=False)
MODEL_PATHS = tuple(Path('/public/huggingface-models/Qwen')/name for name in ('Qwen3-4B','Qwen3-32B'))
# Retain the GPU flocks through CUDA teardown at process exit.
WORKER_GPU_LOCKS = ExitStack()


def now():
    return datetime.now(BEIJING)


def check_stops(run, watcher):
    paths = [run / 'first_failure.lock', run / 'STOP', *(Path(p) for p in watcher['historical_stop_paths_honored'])]
    for path in paths:
        if path.exists():
            raise RuntimeError(f'stop_barrier {path}')


def partial(run, code, *, resource=False, detail=None):
    if not (run / 'verdict.json').exists():
        write_json(run / 'verdict.json', dict(verdict='MODIFY_TEACHER_OR_LAYOUT' if resource else 'STOP',
                   reason_codes=[code], detail=detail, complete=False, counts={}, span=None, lambda_init=None,
                   opd_usable=None, teacher_increment_pass=None, **POLICY))


def record_failure(run, code, detail, *, resource=False):
    try:
        with (run / 'first_failure.lock').open('x'):
            pass
    except FileExistsError:
        return
    partial(run, code, resource=resource, detail=detail)
    write_json(run / 'first_failure.json', detail)


def wait_for(run, watcher, predicate):
    while True:
        check_stops(run, watcher)
        value = predicate()
        if value is not None:
            return value
        time.sleep(2)


def result_path(run, task, greedy=False):
    return run / ('greedy' if greedy else task['split']) / h('directory',task['task_id']) / 'result.json'


def read_result(run, task, greedy=False):
    row = json.loads(result_path(run,task,greedy).read_bytes())
    require(all(row[key] == task[key] for key in ('task_id','depth','split','task_type','scene_group','template')),
            'result roster mismatch')
    return row


def collect_results(run, watcher, tasks, greedy=False):
    wait_for(run,watcher,lambda: True if all(result_path(run,task,greedy).is_file() for task in tasks) else None)
    return [read_result(run,task,greedy) for task in tasks]


def partition_work(roster, replicas, roster_sha):
    require(replicas in (1,2), 'unsupported replica count')
    owners = {}
    for split in ('fit','heldout'):
        index = 0
        for task in roster[split]:
            if split == 'fit' and task['depth'] == 0:
                owners[task['task_id']] = 1
            else:
                owners[task['task_id']] = 1+index%replicas
                index += 1
    return dict(replicas=replicas, roster_sha=roster_sha, owners=owners)


def validate_launch(run, watcher, pair):
    from w2s.gpu_queue import lock_file

    env = os.environ
    spec = json.loads((run/f'pair{pair}_handoff.json').read_bytes())
    uuids = spec['uuids']
    fds = [int(env[key]) for key in ('W2S_STAGE0_PAIR_LOCK_FD','W2S_QUEUE_HELD_QUEUE_LOCK_FD')]
    require(env['W2S_QUEUE_LOCK_PROTOCOL'] == 'stage0-handoff-v1' and len(uuids) == len(set(uuids)) == 2
            and set(uuids) <= set(watcher['allowed_gpu_uuids']) and env['CUDA_VISIBLE_DEVICES'] == ','.join(uuids)
            and spec['pair'] == pair and spec['supervisor_pid'] == int(env['W2S_QUEUE_PARENT_PID']) == os.getppid()
            and len(set(fds)) == 2, 'invalid pair launch contract')
    paths = [run/f'pair{pair}.lock', run/'supervisor.lock']
    for fd, path in zip(fds,paths):
        actual, named = os.fstat(fd), path.stat()
        require(stat.S_ISREG(actual.st_mode) and (actual.st_dev,actual.st_ino) == (named.st_dev,named.st_ino),
                f'inherited lock inode mismatch {path}')
        external_lock = lock_file(path)
        if external_lock is not None:
            external_lock.close()
            raise ValueError(f'unlocked inherited descriptor {path}')
    if pair == 2:
        require(json.loads((run/'probe.json').read_bytes())['status'] == 'PASS', 'replica requires probe PASS')
    return spec


def startup_preflight(run, watcher, pair):
    import alfworld
    import pynvml
    import scipy
    import torch
    from .analyze import evaluate, fit_lock
    from .models import Models, prepare_models
    from .probe import Guard, ResourceFailure, adapter_sha, probe

    check_stops(run,watcher)
    spec = validate_launch(run,watcher,pair)
    binding = json.loads((run/'roster.json').read_bytes())
    launch = json.loads((run/'launch_config.json').read_bytes())
    roster = binding['roster']
    roster_sha = digest(roster)
    require(spec['roster_sha'] == binding['sha256'] == launch['roster_sha'] == roster_sha
            and roster['train_sha'] == launch['train_sha'] and roster['checksums'] == launch['checksums'] == CHECKSUMS
            and all(list_sha(task['task_id'] for task in roster[k]) == CHECKSUMS[k] for k in ('fit','heldout'))
            and file_sha(Path(__file__).with_name('excluded_45.txt')) == CHECKSUMS['excluded'], 'frozen roster mismatch')
    require(shutil.disk_usage(run).free >= 10*2**30, 'Stage 0 needs at least 10 GiB free')
    with tempfile.TemporaryFile(dir=run) as output:
        output.write(b'writable')
    prepared = prepare_models(MODEL_PATHS)
    require(not torch.cuda.is_initialized(), 'CPU startup initialized CUDA before handoff')
    pynvml.nvmlInit()
    return SimpleNamespace(spec=spec, roster=roster, roster_sha=roster_sha, prepared=prepared, torch=torch,
                           Models=Models, Guard=Guard, ResourceFailure=ResourceFailure, probe=probe,
                           adapter_sha=adapter_sha, fit_lock=fit_lock, evaluate=evaluate)


def prepare_pair(run, watcher, pair, stack):
    cpu = startup_preflight(run,watcher,pair)

    def stop():
        check_stops(run,watcher)
        for path in (Path(watcher['stop_path']), Path(watcher['global_release_path'])):
            if path.exists():
                raise RuntimeError(f'stop_barrier {path}')
        if now() >= datetime.fromisoformat(watcher['deadline_beijing']):
            raise RuntimeError('stop_barrier watcher deadline')

    acquire_pair(cpu.spec['uuids'],cpu.spec['holders'],watcher,stop,stack)
    return cpu


def append(path, data):
    with path.open('ab') as stream:
        stream.write(encode(data, sort_keys=True) + b'\n')
        stream.flush()


class Experiment:
    def __init__(self, run, roster, models, watcher):
        self.run = run
        self.models = models
        self.roster = roster
        self.watcher = watcher
        self.verified = set()
        self.audit_response = None
        self.behavior = None
        self.tasks = {}
        self.greedy_rows = []
        self.started = time.perf_counter()
        self.accounting = Counter()
        self.pair = 1

    def stop(self):
        check_stops(self.run, self.watcher)

    def env(self, task):
        from w2s.agentic.env_adapter import AlfworldAdapter

        if task['task_id'] not in self.verified:
            verify_game(task, self.roster['train_root'])
            self.verified.add(task['task_id'])
        return AlfworldAdapter(task['game_file'], seed=SEED, max_steps=50, protocol='v2', max_active_envs=1)

    def public(self, env, record, history):
        from w2s.agentic_v4_opd.causal_memory import truncate_student_public

        snapshot = dict(t=record.t, goal=env.goal, obs=record.obs, admissible=list(record.admissible),
                        history_messages=history)
        return truncate_student_public(snapshot,self.models.tokenizer,7840)

    def root_prompt(self, task):
        with closing(self.env(task)) as env:
            root = env.reset()
            return self.models.prompt(self.public(env, root, []))

    def transition(self, task_dir, record, history, observations, triples, env, key,
                   counts, *, prompt=None, greedy=False, audit_first=False):
        from w2s.agentic.env_adapter import ActionNormalizer
        from w2s.agentic_v4_opd.rollout import _history_after
        from .features import flags_for
        from .probe import audit

        self.stop()
        started = time.perf_counter()
        public = self.public(env, record, history) if prompt is None or audit_first else None
        prompt = self.models.prompt(public) if prompt is None else prompt
        response = self.models.draw(prompt, key, greedy=greedy)
        counts['actor_seconds'] += time.perf_counter()-started
        counts['actor_prefill_ids'] += len(prompt)
        counts['actor_cached_input_ids'] += len(response['raw_ids'])-1
        counts['generated_ids'] += len(response['raw_ids'])
        if audit_first:
            self.audit_response = response
            self.behavior = audit(self.models, response, public['admissible'])
        parsed = ActionNormalizer().normalize(response['text'], list(record.admissible))
        executed = parsed.action if parsed.valid else response['action']
        started = time.perf_counter()
        after = env.step(executed)
        counts['env_seconds'] += time.perf_counter()-started
        counts['env_steps'] += 1
        require(after.raw_env_done == env._won, 'raw_env_done/won mismatch')
        flags = flags_for(record.obs, executed, after.obs, parsed.valid, response['parsed'], observations, triples)
        counts['strict_format'] += response['mask_audit']['strict_format']
        counts['valid_actions'] += flags['valid']
        counts['truncations'] += response['truncated']
        history = _history_after(history, SimpleNamespace(text=response['text']), after)
        event = dict(key=key, t=record.t, response=response, action=executed, flags=flags,
                     env_digest=after.digest, raw_env_done=after.raw_env_done, won=bool(env._won))
        append(task_dir / 'transitions.jsonl', event)
        return after, history, event

    def terminal(self, record, env):
        require(record.done and record.raw_env_done == env._won, 'trajectory terminal integrity')
        require(record.raw_env_done or record.t == 50, 'trajectory incomplete')
        return dict(won=int(env._won), raw_env_done=record.raw_env_done, leaf_steps=record.t,
                    local_step_limit=record.local_step_limit_reached)

    def forest(self, task, *, audit_first=False, greedy=False):
        from w2s.agentic_v4_opd.rollout import state_digest
        from .features import norm, z_features

        self.stop()
        task_id, depth = task['task_id'], task['depth']
        task_dir = result_path(self.run,task,greedy).parent
        write_json(self.run/f'pair{self.pair}_task.json',dict(task_id=task_id,depth=depth,greedy=greedy,split=task['split']))
        task_dir.mkdir(parents=True, exist_ok=False)
        row = {key: task[key] for key in ('task_id', 'split', 'depth', 'task_type', 'scene_group', 'template')}
        counts = Counter()
        node, traces, leaves, rewards, scores, shadow = None, [], [], [], [], []
        seen_observations, seen_triples = set(), set()

        def snapshot(env, record, history, transitions, *, node=False):
            should_shadow = not greedy and task['shadow'] and record.t <= 10
            if not should_shadow and not node:
                return None
            public = self.public(env, record, history)
            prompt = self.models.prompt(public)
            previous = transitions[-1]['response'] if transitions else None
            z = z_features(record.t, [r['flags'] for r in transitions])
            context = dict(prompt_ids=prompt, previous=previous, z=z, public=public,
                           cycle=bool(transitions and transitions[-1]['flags']['action_obs_cycles']))
            if should_shadow:
                shadow.append(context)
            return context

        with closing(self.env(task)) as env:
            started = time.perf_counter()
            root = record = env.reset()
            counts['env_seconds'] += time.perf_counter()-started
            require(root.raw_env_done == env._won, 'reset terminal integrity')
            seen_observations.add(norm(root.obs))
            history = []
            root_state = state_digest(root, history)
            root_goal = env.goal
            while not record.done and record.t < (50 if greedy else depth):
                context = snapshot(env,record,history,traces)
                seed = ('greedy',task_id,record.t) if greedy else ('prefix',task_id,depth,record.t)
                record,history,event = self.transition(task_dir,record,history,seen_observations,
                       seen_triples,env,seed,counts,prompt=context['prompt_ids'] if context else None, greedy=greedy)
                traces.append(event)
            prefix_counts = dict(counts)
            if record.done:
                row.update(self.terminal(record,env), group=False, reason='greedy' if greedy else 'early_terminal',
                           actual_depth=record.t, K=None, y_mix=None, v=None, prefix=prefix_counts)
            else:
                context = snapshot(env,record,history,traces,node=True)
                started = time.perf_counter()
                features,timing = self.models.node(context['prompt_ids'],context['previous'])
                counts['node_seconds'] += time.perf_counter()-started
                counts['node_teacher_ids'] += timing['ids']
                counts['node_teacher_calls'] += timing['calls']
                counts['node_teacher_ms'] += timing['ms']
                features.update(context['z'])
                feature_row = dict(**row, features=features, missing={key: val is None for key,val in features.items()},
                                   timing=timing, prompt_sha256=digest(context['prompt_ids']),
                                   previous_sha256=digest(context['previous']) if context['previous'] else None)
                feature_sha = digest(feature_row)
                write_json(task_dir / 'causal_feature.json', dict(record=feature_row, sha256=feature_sha))
                row.update(features=features, feature_sha256=feature_sha, saturation=timing['saturation'])
                node = record
                prefix_history = history
                prefix_state = state_digest(node,history)
                checks = []
                for leaf in range(4):
                    self.stop()
                    started = time.perf_counter()
                    record = node if leaf == 0 else env.replay([event['action'] for event in traces],
                                            [root.digest] + [event['env_digest'] for event in traces])[-1]
                    if leaf:
                        counts['replay_steps'] += depth
                        counts['replay_seconds'] += time.perf_counter()-started
                        require(env.goal == root_goal and state_digest(env.records[0], []) == root_state,
                                'replay goal/root mismatch')
                        replay_history = []
                        for event, replay in zip(traces, env.records[1:]):
                            replay_history += [dict(role='assistant',content=event['response']['text']),
                                               dict(role='user',content=replay.obs)]
                            require(replay.raw_env_done == event['raw_env_done'] == event['won'], 'replay terminal mismatch')
                        require(replay_history == prefix_history, 'replayed exact public history mismatch')
                    history = prefix_history
                    branch_state = state_digest(record,history)
                    require(branch_state == prefix_state and not record.done and not env._won, 'sibling branch mismatch')
                    checks.append(branch_state)
                    observations, triples = seen_observations.copy(), seen_triples.copy()
                    events = []
                    late = {k: h('late',task_id,depth,leaf,k) for k in range(2,50-depth)}
                    write_json(task_dir / f'leaf_{leaf}_plan.json',dict(depth=depth,late={str(k):v for k,v in late.items()}))
                    while not record.done and record.t < 50:
                        branch = context if not events else snapshot(env,record,history,traces+events) if leaf == 0 else None
                        seed = ('leaf',task_id,depth,leaf,record.t)
                        record,history,event = self.transition(task_dir,record,history,observations,triples,
                            env,seed,counts,prompt=branch['prompt_ids'] if branch else None,
                            audit_first=audit_first and self.audit_response is None)
                        events.append(event)
                    terminal = self.terminal(record,env)
                    rewards.append(terminal)
                    leaves.append([event['response'] for event in events])
                    picked_late = min((k for k in late if k < len(events)), key=lambda k:(late[k],k),default=None)
                    leaf_scores = []
                    for k,event in enumerate(events):
                        purposes = []
                        if k == 0:
                            purposes.append('direction')
                        if k <= 1 and depth+k <= 11:
                            purposes.append('3B')
                        if k == picked_late:
                            purposes.append('late')
                        if purposes:
                            self.stop()
                            started = time.perf_counter()
                            score = self.models.response(event['response'])
                            counts['suffix_seconds'] += time.perf_counter()-started
                            purpose = '3b' if '3B' in purposes else 'offline'
                            counts[purpose+'_teacher_ids'] += score['timing']['ids']
                            counts[purpose+'_teacher_ms'] += score['timing']['ms']
                            if purpose == '3b':
                                for span in ('Action','Full'):
                                    counts[f'3b_{span}_tokens'] += score[span]['count']
                            leaf_scores.append(dict(score,k=k,leaf=leaf,depth=depth+k,purposes=purposes,flags=event['flags']))
                    scores.append(leaf_scores)
                    append(task_dir / 'terminal.jsonl', dict(terminal, leaf=leaf, suffix_steps=len(events),
                           resp_tokens=sum(len(e['response']['raw_ids']) for e in events),
                           invalid_actions=sum(not e['flags']['valid'] for e in events),
                           truncations=sum(e['response']['truncated'] for e in events), scores=leaf_scores))
                terminals = [json.loads(line) for line in (task_dir / 'terminal.jsonl').read_bytes().splitlines()]
                require(len(terminals) == 4, 'terminal join')
                won = [item['won'] for item in terminals]
                k = sum(won)
                row.update(group=True, K=k, y_mix=int(0<k<4), v=k*(4-k)/16, all_0=k==0, all_1=k==4,
                           prefix=prefix_counts, replay_digests=checks, scores=scores,
                           first_progress=[leaf[0]['flags']['progress'] for leaf in scores], rewards=won,
                           **{key:[item[key] for item in terminals] for key in ('leaf_steps','suffix_steps','resp_tokens',
                                'invalid_actions','truncations','local_step_limit','raw_env_done')})
        if task['shadow']:
            write_json(task_dir/'shadow_snapshots.json', dict(sha256=digest(shadow), snapshots=shadow))
        row.update(accounting=dict(counts),pair=self.pair)
        expected_ids = prefix_counts.get('generated_ids',0)+sum(row.get('resp_tokens',[]))
        require(counts['generated_ids'] == expected_ids and counts['env_steps'] <= (50 if greedy else 200-3*depth),
                'unique forest budget discrepancy')
        write_json(task_dir/'result.json', row)
        self.accounting.update(counts)
        require(not (not greedy and task_id in self.tasks), 'duplicate task result')
        if greedy:
            self.greedy_rows.append(row)
        else:
            self.tasks[task_id] = row
        return row,leaves

    def shadow(self, fit, lock, probe_report):
        from .analyze import bin_index, nearest, predict

        reference, gated, reports = [], [], []
        cheap_seconds = 0.0
        for task in (r for r in self.roster['fit'] if r['shadow']):
            self.stop()
            task_id, cap = task['task_id'], task['cap']
            snapshots = json.loads((self.run/'fit'/h('directory',task_id)/'shadow_snapshots.json').read_bytes())
            records = snapshots['snapshots']
            require(digest(records) == snapshots['sha256'], 'shadow snapshots integrity')
            ref_hits, gate_hits, candidate, reachable = [], [], [], False
            for rec in records:
                depth = rec['z']['d']
                started = time.perf_counter()
                x, timing = self.models.node(rec['prompt_ids'],rec['previous'])
                x.update(rec['z'])
                p = float(predict([dict(features=x)],'full',lock['models']['full'])[0][0]) if lock['fit_sufficient'] else None
                reference.append(dict(timing, task_id=task_id, depth=depth, p=p, wall_seconds=time.perf_counter()-started))
                if 1 <= depth < cap:
                    reachable = True
                    if p is not None and p >= lock['tau']:
                        ref_hits.append(depth)
            calls, gate_extra = 0, 0.0
            for rec in records:
                depth = rec['z']['d']
                if not 1 <= depth < cap:
                    continue
                started = time.perf_counter()
                cheap, _ = self.models.node(rec['prompt_ids'],rec['previous'],teacher=False)
                cheap.update(rec['z'])
                if lock['fit_sufficient']:
                    predict([dict(features=cheap)],'cheap',lock['models']['cheap'])
                wall = time.perf_counter()-started
                cheap_seconds += wall
                if calls >= 2 or not lock['fit_sufficient']:
                    continue
                if cheap['H_S_entry'] < lock['medians'][bin_index(depth)] and not rec['cycle']:
                    continue
                candidate.append(depth)
                calls += 1
                started = time.perf_counter()
                x, timing = self.models.node(rec['prompt_ids'],rec['previous'])
                x.update(rec['z'])
                p = float(predict([dict(features=x)],'full',lock['models']['full'])[0][0])
                wall = time.perf_counter()-started
                increment = timing.get('teacher_gpu_ms',timing['ms'])/1000 + max(0,wall-timing['ms']/1000)
                gate_extra += increment
                gated.append(dict(timing, task_id=task_id, depth=depth, p=p, wall_seconds=wall))
                if p >= lock['tau']:
                    gate_hits.append(depth)
                    break
            reports.append(dict(task_id=task_id, ref_hits=ref_hits, gate_hits=gate_hits, candidates=candidate,
                reachable=reachable, early_terminal=not records or records[-1]['z']['d'] < cap,
                forced=not gate_hits and any(r['z']['d']==cap for r in records), extra_seconds=gate_extra))
        accum = lambda rows: dict(calls=len(rows), ids=sum(r['ids'] for r in rows),
            gpu_ms=sum(r.get('teacher_gpu_ms',r['ms']) for r in rows), p50=nearest([r['ms'] for r in rows],.5),
            p95=nearest([r['ms'] for r in rows],.95))
        a,b = accum(reference),accum(gated)
        shadow_tasks = {task['task_id'] for task in self.roster['fit'] if task['shadow']}
        c = Counter()
        for row in fit:
            if row['task_id'] in shadow_tasks:
                c.update(row['accounting'])
        span = lock['span']
        throughput = probe_report['self_floor']['teacher_opd_tokens_per_second']
        estimated = c[f'3b_{span}_tokens'] / throughput if span else None
        baseline = c['actor_seconds']+c['env_seconds']+c['replay_seconds']+cheap_seconds
        baseline += estimated if estimated is not None else 0
        extra = sum(r['extra_seconds'] for r in reports)
        ref_pos = sum(bool(r['ref_hits']) for r in reports)
        retained = sum(bool(r['ref_hits'] and r['gate_hits']) for r in reports)
        hits = sum(bool(r['gate_hits']) for r in reports)
        reachable = sum(r['reachable'] for r in reports)
        result = dict(reference=a,gated=b,saving=1-b['ids']/a['ids'] if a['ids'] else None,
                       retention=retained/ref_pos if ref_pos else None, retained=retained,ref_positive=ref_pos,
                       trigger=hits/reachable if reachable else None,trigger_numerator=hits,trigger_denominator=reachable,
                       ratio=(baseline+extra)/baseline if estimated is not None and baseline else None,
                       baseline_seconds=baseline, increment_seconds=extra, cheap_seconds=cheap_seconds,
                       estimated_3b_teacher_and_backward_seconds=estimated, actor_seconds=c['actor_seconds'],
                       environment_seconds=c['env_seconds'], replay_seconds=c['replay_seconds'],
                       early_terminals=sum(r['early_terminal'] for r in reports),forced=sum(r['forced'] for r in reports))
        write_json(self.run/'shadow_timing.json',dict(summary=result,trajectories=reports,reference=reference,gated=gated))
        return result

    def summary(self):
        rows = list(self.tasks.values())
        sampled = [row for row in rows if row['group']]
        by_depth = {str(d):[r for r in sampled if r['depth']==d] for d in sorted({r['depth'] for r in rows})}
        by_type = {kind:[r for r in sampled if r['task_type']==kind] for kind in sorted({r['task_type'] for r in rows})}
        summarize = lambda groups: {key:dict(n=len(v),any_win=sum(bool(r['K']) for r in v),
                entry_saturated=sum(r['saturation'] for r in v)) for key,v in groups.items()}
        outcomes = Counter()
        solo = [r for r in rows if not r['group']]
        for row in rows:
            outcomes[f'K{row["K"]}' if row['group'] else f'singleton_{row["won"]}'] += row['accounting']['generated_ids']
        elapsed = time.perf_counter()-self.started
        total = int(self.accounting['env_steps'])
        action_counts = dict(total=total, strict=int(self.accounting['strict_format']),
                             valid=int(self.accounting['valid_actions']),
                             strict_rate=self.accounting['strict_format']/total,
                             admissible_rate=self.accounting['valid_actions']/total)
        both_depths = summarize({'root':[r for r in sampled if r['depth']==0],
                                  'nonroot':[r for r in sampled if r['depth']>0]})
        report = dict(group_by_branch_depth=both_depths, action_counts=action_counts, sampled_total=len(rows), accounting=dict(self.accounting),elapsed_seconds=elapsed,
                      allocated_gpu_hours=2*(elapsed+self.accounting.get('pair2_elapsed_seconds',0))/3600, teacher_decode_tokens=self.models.teacher_decode_tokens,
                      shared_early_terminals=len(solo), singleton_wins=sum(r['won'] for r in solo),
                      group_any_win=sum(bool(r['K']) for r in sampled),group_denominator=len(sampled),
                      distinct_sampled_winners=sum(bool(r.get('K') or r.get('won')) for r in rows),
                      greedy_n=len(self.greedy_rows), greedy_wins=sum(r['won'] for r in self.greedy_rows),
                      by_type=summarize(by_type),by_depth=summarize(by_depth),ids_by_outcome=dict(outcomes))
        write_json(self.run/'accounting.json',report)


def run_pair(run, watcher, pair):
    cpu = None
    guard = None
    probe_started = time.perf_counter()
    try:
        cpu = prepare_pair(run,watcher,pair,WORKER_GPU_LOCKS)
        uuids = cpu.spec['uuids']
        sentinels = [cpu.torch.empty(4096,dtype=cpu.torch.uint8,device=f'cuda:{i}') for i in range(2)]
        write_json(run/f'pair{pair}_cuda_claim.json',dict(uuids=uuids,pid=os.getpid(),at_beijing=now().isoformat()))
        roster, roster_sha = cpu.roster, cpu.roster_sha
        guard = cpu.Guard(uuids,run,stop=lambda: check_stops(run,watcher),pair=pair)
        models = cpu.Models(guard,cpu.prepared)
        del sentinels
        experiment = Experiment(run,roster,models,watcher)
        experiment.started = probe_started
        experiment.pair = pair
        experiment.accounting['loading_seconds'] = time.perf_counter()-probe_started
        report = cpu.probe(experiment,roster) if pair == 1 else json.loads((run/'probe.json').read_bytes())
        require(report['status']=='PASS' and models.teacher_decode_tokens==0, 'probe gate')
        if pair == 2:
            require(report['snapshot']['adapter'] == cpu.adapter_sha(models.adapter), 'replica initialization mismatch')
            for directory in map(Path,models.paths):
                for filename, expected in report['snapshot']['files'][directory.name].items():
                    actual=(directory/filename).stat()
                    require((actual.st_size,actual.st_mtime_ns)==(expected['bytes'],expected['mtime_ns']),
                            'replica checkpoint changed after probe')
            guard.phase('replica_loaded')
            guard.stop_sampling()
        else:
            experiment.accounting['optimizer_probe_seconds'] = report['calibration']['elapsed_seconds']
        work_path = run/'assignment.json'
        wait_for(run,watcher,lambda: True if work_path.is_file() else None)
        work = json.loads(work_path.read_bytes())
        require(work == partition_work(roster,work['replicas'],roster_sha) and pair <= work['replicas'], 'worker assignment')
        production = []
        work_steps = sum(200-3*t['depth'] + 50*bool(t['greedy'])
                         for split in ('fit','heldout') for t in roster[split]
                         if work['owners'][t['task_id']] == pair and t['task_id'] not in experiment.tasks)
        production_start = now()
        for task in roster['fit']:
            key = task['task_id']
            if work['owners'][key] == pair and key not in experiment.tasks:
                started = time.perf_counter()
                row, _ = experiment.forest(task)
                if len(production) < 3:
                    production.append(dict(task_id=key, max_steps=200-3*task['depth'],
                                           seconds=time.perf_counter()-started, **row['accounting']))
                    nominal_steps = sum(item['max_steps'] for item in production)
                    actor_seconds = sum(item['actor_seconds'] for item in production)
                    seconds_per_step = sum(item['seconds'] for item in production) / nominal_steps
                    projected = production_start + timedelta(seconds=seconds_per_step*work_steps)
                    write_json(run/f'pair{pair}_eta.json', dict(
                        observed_at_beijing=now().isoformat(), projected_at_beijing=projected.isoformat(),
                        production_start_beijing=production_start.isoformat(), replicas=work['replicas'],
                        assigned_max_steps=work_steps, sample=production,
                        actor_tokens_per_second=sum(item['generated_ids'] for item in production)/actor_seconds,
                        basis='Early fit wall time per bounded step extrapolated to assigned work; shadow and analysis excluded'))
        if pair == 1:
            fit = collect_results(run,watcher,roster['fit'])
            lock = cpu.fit_lock(run,fit,report['calibration']['lambda_init'],roster_sha)
            started = time.perf_counter()
            shadow = experiment.shadow(fit,lock,report)
            experiment.accounting['shadow_seconds'] = time.perf_counter()-started
        else:
            wait_for(run,watcher,lambda: True if (run/'shadow_timing.json').is_file() else None)
        require((run/'fit_lock.json').is_file(), 'heldout seal still locked')
        for task in roster['heldout']:
            if work['owners'][task['task_id']] != pair:
                continue
            experiment.forest(task)
            if task['greedy']:
                experiment.forest(task,greedy=True)
        require(models.teacher_decode_tokens==0, 'teacher decode invariant')
        if pair == 2:
            write_json(run/'pair2_complete.json',dict(elapsed_seconds=time.perf_counter()-probe_started,
                       resources=guard.report(), accounting=dict(experiment.accounting)))
            return 0
        heldout = collect_results(run,watcher,roster['heldout'])
        greedy = collect_results(run,watcher,[task for task in roster['heldout'] if task['greedy']],greedy=True)
        if work['replicas']==2:
            completed = run/'pair2_complete.json'
            wait_for(run,watcher,lambda: True if completed.is_file() else None)
            experiment.accounting['pair2_elapsed_seconds'] = json.loads(completed.read_bytes())['elapsed_seconds']
        rows = fit + heldout + greedy
        for row in rows:
            require(row['pair'] == work['owners'][row['task_id']], 'result writer identity')
            if row['pair'] == 2:
                experiment.accounting.update(row['accounting'])
        experiment.tasks = {row['task_id']:row for row in fit+heldout}
        experiment.greedy_rows = greedy
        require(len(fit)==48 and len(heldout)==72 and len(greedy)==36, 'production roster completion')
        require(experiment.accounting['env_steps'] <= 22992 and experiment.accounting['generated_ids'] <= 2207232,
                'closed run generation budget')
        experiment.stop()
        started = time.perf_counter()
        cpu.evaluate(run,heldout,fit,shadow,roster_sha)
        experiment.accounting['analysis_seconds'] = time.perf_counter()-started
        experiment.summary()
    except Exception as error:
        resource = cpu is not None and isinstance(error, (cpu.ResourceFailure, cpu.torch.cuda.OutOfMemoryError))
        if resource:
            code = 'cuda_oom' if isinstance(error,cpu.torch.cuda.OutOfMemoryError) else 'reserved_memory_ceiling'
        elif str(error) == 'no_calibratable_real_RL':
            code = str(error)
        else:
            code = 'stop_barrier' if str(error).startswith('stop_barrier') else 'integrity_or_numerical_failure'
        detail = dict(error=str(error),traceback=traceback.format_exc(),pair=pair)
        if guard is not None:
            detail['resources'] = guard.report()
        record_failure(run,code,detail,resource=resource)
        return 1
    finally:
        if guard is not None:
            guard.stop_sampling()
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--pair',type=int,choices=(1,2),required=True)
    args = parser.parse_args()
    release = Path(__file__).resolve().parents[2]
    run = args.run.resolve()
    require(run.parent == ROOT/'runs' and release.parent == ROOT/'releases', 'new-server run/release boundaries')
    watcher = json.loads((release/'watcher_receipt.json').read_bytes())
    return run_pair(run,watcher,args.pair)


if __name__ == '__main__':
    raise SystemExit(main())
