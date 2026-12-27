"""Linux exec boundary. Verify the inherited lease before importing model libraries."""
import atexit
import ctypes
from dataclasses import asdict
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID

from . import runtime_data as rd
from .eval_runner import build_worker_env, publish_file, read_json
from .leases import flock_retry, process_title
from .spec import MODELS, Protocol


def title(task, *, end_time=None):
    import setproctitle
    name = process_title('w2s_lat_'+task.lower(), end_time=end_time)
    setproctitle.setproctitle(name)
    if ctypes.CDLL(None).prctl(15, name.encode(), 0, 0, 0):
        raise OSError('process title failed')


def admit(job):
    import fcntl
    expected = job['uuid']
    if (os.getppid() != job['parent'] or os.environ['CUDA_DEVICE_ORDER'] != 'PCI_BUS_ID'
            or os.environ['CUDA_VISIBLE_DEVICES'] != str(job['index'])):
        raise ValueError('parent or visibility mismatch')
    for fd, path in job['leases']:
        if not os.path.samestat(os.fstat(fd), os.stat(path, follow_symlinks=False)):
            raise ValueError('lease identity mismatch')
        flock_retry(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if len(job['leases']) != 2 or Path(job['leases'][0][1]).name != expected+'.lock':
        raise ValueError('missing lease')
    driver = ctypes.CDLL('libcuda.so.1')
    dev, uuid, ctx = ctypes.c_int(), (ctypes.c_ubyte*16)(), ctypes.c_void_p()
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(dev), 0)
            or driver.cuDeviceGetUuid(ctypes.byref(uuid), dev) or 'GPU-'+str(UUID(bytes=bytes(uuid))) != expected):
        raise ValueError('physical index does not resolve to leased UUID')
    if driver.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev):
        raise RuntimeError('primary context failed')
    atexit.register(driver.cuDevicePrimaryCtxRelease_v2, dev)
    event = dict(event='cuda_primary_context_ready', uuid=expected, pid=os.getpid(), ppid=os.getppid(),
                 role=job['task'], start_time=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
    publish_file(Path(job['slot'])/'context.json', event)


def _space(key, cfg):
    from transformers import AutoConfig, AutoTokenizer
    from .tokens import ActionSpace
    path = cfg['models'][key]
    options = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(path, **options)
    tok = AutoTokenizer.from_pretrained(path, **options)
    return ActionSpace.bind(MODELS[key], tok, embedding_rows=config.vocab_size, head_rows=config.vocab_size,
                            tied=config.tie_word_embeddings)


def _spaces(cfg):
    student, teacher, plus = [_space(key, cfg) for key in ('qwen4', 'r1_15', 'justrl')]
    student.mapping_to(teacher)
    if teacher.actions != plus.actions or teacher.by_id != plus.by_id or teacher.tokenizer.chat_template != plus.tokenizer.chat_template:
        raise ValueError('incompatible teacher pair')
    return student, teacher


def _prepare(root, cfg, protocol):
    from .grade import audit_gold_panels
    from .tokens import render, common_boundaries
    spaces = _spaces(cfg)
    audit_gold_panels({k: [r['gold'] for r in read_json(path)] for k, path in cfg['panels'].items()})

    def validate(text):
        prompts = [render(s, text, protocol=protocol) for s in spaces]
        common_boundaries(*prompts)
        if max(len(p.ids) for p in prompts) > protocol.prompt_cap:
            raise ValueError('overlength input: revise offline manifest without truncating')
    rd.prepare(root, cfg, protocol=protocol, validate=validate)


def _wait(path, job):
    while not path.exists():
        if os.getppid() != job['parent'] or (Path(job['attempt'])/'abort').exists():
            raise RuntimeError('lost supervisor or failed peer')
        time.sleep(.2)


def _loaded(job):
    import torch
    used = torch.cuda.memory_allocated()
    if not used:
        raise RuntimeError('missing model preload')
    publish_file(Path(job['slot'])/'loaded.json', dict(event='model_shard_loaded', uuid=job['uuid'],
                                                        pid=os.getpid(), allocated=used))
    _wait(Path(job['attempt'])/'go', job)


def _inference(job, root, cfg, protocol):
    import vllm
    from vllm.sampling_params import RequestOutputKind
    from transformers import AutoConfig
    from . import policy_export as pe, workers
    from .tokens import render
    if vllm.__version__ != '0.11.0' or os.environ['VLLM_USE_FLASHINFER_SAMPLER'] != '0':
        raise ValueError('unapproved vLLM runtime')
    task = job['task']
    evaluation = task not in ('cal4', 'rollout')
    if task in rd.EARLY_SHARDS_4 and task not in rd.early_shards(rd.early_shard_count(cfg)):
        raise ValueError('unexpected early evaluation shard')
    model_key = rd.BASE_EVAL_MODELS.get(task, 'qwen4')
    space = _space(model_key, cfg)
    model = cfg['models'][model_key]
    cap = protocol.eval_cap if evaluation else protocol.response_cap
    context = 36864 if evaluation else 3072
    offloaded_rollout = (task == 'rollout' and bool(cfg.get('single_gpu_4b', False)))
    kv_gib = int(cfg.get('rollout_kv_cache_gib', 14))
    rollout_seqs = int(cfg.get('rollout_max_num_seqs', 64 if offloaded_rollout else 32))
    params = ({} if evaluation else dict(enforce_eager=True) if offloaded_rollout
              else dict(kv_cache_memory_bytes=kv_gib*2**30, enforce_eager=True))
    llm = vllm.LLM(model=model, dtype='bfloat16', tensor_parallel_size=1, generation_config='vllm',
                   enable_prefix_caching=False, max_model_len=context,
                   max_num_seqs=128 if evaluation else rollout_seqs,
                   max_num_batched_tokens=4096, enable_chunked_prefill=True, trust_remote_code=False,
                   gpu_memory_utilization=.88 if evaluation else (.75 if offloaded_rollout else .40), **params)
    if task != 'rollout':
        _loaded(job)
    if task == 'rollout' or evaluation and task not in rd.BASE_EVAL_MODELS:
        if evaluation:
            snapshot = root/'exports'/rd.eval_manifest(root, task, protocol).weights
            identity = read_json(snapshot/'manifest.json')['identity']
        else:
            snapshot, identity = Path(job['snapshot']), job['version']
        config = AutoConfig.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        pe.apply_snapshot(llm, snapshot, config, pe.Version(**identity))

    def generate(rows):
        prompts = [list(render(space, r['text'], protocol=protocol).ids) for r in rows]
        if any(len(p)+cap > context for p in prompts):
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

    if evaluation:
        def decode(ids):
            body = ids[:-1] if ids[-1] == space.model.eos else ids
            return space.tokenizer.decode(body, skip_special_tokens=False)
        rd.evaluate(root, task, protocol, generate, decode, model=space.model)
    elif task == 'cal4':
        rows = workers.requests(read_json(root/'inputs/calibration.json'), 0, protocol, calibration=True)
        publish_file(root/'cal4.json', generate(rows))
        rd.receipt(root, task, [root/'cal4.json'])
    else:
        publish_file(Path(job['slot'])/'samples.json', dict(version=job['version'], rows=generate(job['requests'])))
    return llm


def _rollout(job, cfg, snapshot, version, wanted, group):
    import torch
    folder = Path(job['attempt'])/f'rollout-{version.step}'
    slot = folder/str(group.rank)
    slot.mkdir(parents=True, exist_ok=False)
    count = len(wanted)//group.world
    if count*group.world != len(wanted):
        raise ValueError('unequal rollout shard lengths')
    child = dict(job, task='rollout', parent=os.getpid(), slot=str(slot), snapshot=str(snapshot),
                 version=asdict(version), requests=wanted[group.rank*count:(group.rank+1)*count])
    publish_file(slot/'job.json', child)
    env = build_worker_env(Path(cfg['project_root']), job['worker']+'_sample')
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, '-B', '-u', '-m', 'w2s.latent_opd.worker_entry',
                    str(slot/'job.json')], pass_fds=tuple(fd for fd, _ in job['leases']), env=env, check=True)
    torch.cuda.synchronize()
    publish_file(slot/'reclaimed.json', dict(event='sampler_exited', free_bytes=torch.cuda.mem_get_info()[0]))
    group.sync()
    all_rows = []
    for rank in range(group.world):
        result = read_json(folder/str(rank)/'samples.json')
        if result['version'] != asdict(version):
            raise ValueError('wrong rollout version')
        all_rows.extend(result['rows'])
    return all_rows


def _training(job, root, cfg, protocol):
    import torch
    from transformers import AutoModelForCausalLM
    from . import workers, fsdp_step as fs, student
    group = workers.Group(job['rank'], job['world'])
    task = job['task']
    single_gpu = bool(cfg.get('single_gpu_4b', False))
    if single_gpu and group.world != 1:
        raise ValueError('single_gpu_4b requires single-rank execution')
    torch.cuda.set_device(0)

    def load(key, trainable=False):
        obj = AutoModelForCausalLM.from_pretrained(cfg['models'][key], local_files_only=True,
                  trust_remote_code=False, torch_dtype=torch.float32 if trainable else torch.bfloat16,
                  attn_implementation='sdpa')
        obj.train(trainable).requires_grad_(trainable)
        return obj if trainable else obj.to('cuda:0')

    reference = fs.wrap_model(load('qwen4'))
    _loaded(job)  # Frozen weights are real and independent of rendezvous.
    mesh = None
    if group.world > 1:
        torch.distributed.init_process_group('nccl', rank=group.rank, world_size=group.world,
            init_method=(Path(job['attempt'])/'rendezvous').as_uri(), timeout=timedelta(minutes=40))
        mesh = torch.distributed.device_mesh.init_device_mesh('cuda', (group.world,))
    try:
        if task == 'plan4':
            actor = reference
        elif single_gpu:
            hf = load('qwen4', True)
            hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            actor = student.ControlledModel(hf, bf16_autocast=True).to('cuda:0')
        else:
            actor = fs.wrap_model(load('qwen4', True), mesh=mesh, checkpointing=True)
        models = workers.Models(actor, reference, fs.wrap_model(load('justrl')), fs.wrap_model(load('r1_15')),
                                *_spaces(cfg))
        if task == 'plan4':
            workers.wave_plan(root, models, read_json(root/'cal4.json'), protocol)
        elif task == 'scale4':
            plan = torch.tensor(read_json(root/'plan4.json')['plan'], dtype=torch.float64)
            workers.calibrate(root, models, read_json(root/'cal4.json'), plan, protocol, group)
        else:
            from functools import partial
            l0 = {}
            if task == 'L0':
                exports = cfg.get('export_steps')
                l0 = dict(selection=cfg.get('selection', 'jsd'),
                          competence_gate=cfg.get('competence_gate', 'none'),
                          gate_cal_path=cfg.get('gate_cal_path', 'gate_cal.json'),
                          gate_dose_budget=cfg.get('gate_dose_budget', 100.),
                          dynamic_align_schedule=cfg.get('dynamic_align_schedule'),
                          dynamic_align_band_telemetry=cfg.get('dynamic_align_band_telemetry', False),
                          export_steps=None if exports is None else tuple(exports),
                          keep_checkpoint_steps=tuple(cfg.get('keep_checkpoint_steps', ())))
            workers.train(root, task, models, partial(_rollout, job, cfg), protocol=protocol, group=group,
                          steps=int(cfg.get('train_steps', 300)),
                          scratch=job['scratch'], code_sha=cfg.get('resume_code_sha', cfg['code_sha']),
                          model_id=cfg['model_revisions'],
                          dynamic_align_rho=cfg.get('dynamic_align_rho'),
                          dynamic_align_probe_q=cfg.get('dynamic_align_probe_q', 8),
                          dynamic_align_anchor_steps=cfg.get('dynamic_align_anchor_steps', (1, 50, 100)),
                          cpu_adamw=single_gpu, save_checkpoints=bool(cfg.get('save_checkpoints', True)),
                          save_every=int(cfg.get('checkpoint_every', cfg.get('save_every', 10))), **l0)
        group.sync()
        return models
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(path):
    job = read_json(path)
    doc = read_json(job['doc'])
    cfg, root, protocol = doc['runtime'], Path(doc['run_dir']), Protocol(**doc['protocol'])
    if job['task'] == 'prepare':
        _prepare(root, cfg, protocol)
        return
    if job['task'] in ('paired', 'dynamic'):
        rd.reports(root, protocol, evaluation=job['task']=='paired', dynamic=job['task']=='dynamic')
        return
    task = job['task']
    title(job.get('owner', task), end_time=cfg.get('process_end_time'))
    admit(job)
    handler = _training if task in (*rd.ARMS, 'plan4', 'scale4') else _inference
    resident = handler(job, root, cfg, protocol)
    if task != 'rollout':
        slot = Path(job['slot'])
        publish_file(slot/'parked.json', dict(pg_destroyed=True, pid=os.getpid(), uuid=job['uuid']))
        _wait(slot/'release', job)
    del resident


if __name__ == '__main__':
    main(sys.argv[1])
