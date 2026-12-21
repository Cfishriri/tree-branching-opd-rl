"""Read-only release integrity and CPU runtime checks. Never construct an engine."""
from contextlib import contextmanager, ExitStack
import ctypes
import hashlib
from importlib import import_module, metadata, util
import inspect
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


_REQUIRED = ('w2s/__init__.py', 'w2s/answers.py', 'w2s/sympy_verifier.py', 'scripts/w2s_latent_opd_queue.py',
             'w2s/latent_opd/__init__.py', 'w2s/latent_opd/preflight.py',
             'w2s/latent_opd/launch.py', 'scripts/__init__.py',
             'scripts/w2s_latent_opd_preflight.py', 'scripts/w2s_latent_opd_wake.sh')
_CREDENTIAL = re.compile(
    r'''(?ix)\b[a-z0-9_]*(?:password|passwd|api[_-]?key|secret|token)'''
    r'''["']?\s*[:=]\s*(?![a-z_]\w*\.\w+\()["']?(?![$<{\s"']|os\.|None\b)[\w+/.-]{2,}'''
    r'''|\b(?:gh[pousr]_|github_pat_|hf_|sk-)[a-z0-9_-]{20,}'''
    r'''|-----BEGIN\s+(?:[A-Z]+\s+)?PRIVATE\s+KEY-----|\bBearer\s+[\w.-]{10,}'''
    r'''|://[^\s/:@]+:[^\s/@]+@''')


def build_release_manifest(repo_root, *, version, git_sha=None):
    root = Path(repo_root).resolve(strict=True)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', version) or (
            git_sha is not None and not re.fullmatch('[0-9a-fA-F]{40}', git_sha)):
        raise ValueError('invalid release identity')
    paths = {root/name for name in _REQUIRED} | set((root/'w2s/latent_opd').glob('*.py'))
    files = {}
    for path in sorted(paths, key=lambda x: x.as_posix()):
        key = path.relative_to(root).as_posix()
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f'missing or redirected release file: {key}')
        raw = path.read_bytes()
        if b'\r' in raw or (path.suffix == '.sh' and not raw.endswith(b'\n')):
            raise ValueError(f'expected Unix LF: {key}')
        if _CREDENTIAL.search(raw.decode('utf8')):
            raise ValueError(f'possible plaintext credential: {key}')
        files[key] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return dict(version=version, git_sha=git_sha, files=files)


def audit_release_tree(release_root, manifest):
    root = Path(release_root).resolve(strict=True)
    actual = build_release_manifest(root, version=manifest['version'], git_sha=manifest.get('git_sha'))
    if actual != manifest:
        raise ValueError('release file list, size or SHA256 mismatch')
    for name in ('w2s', 'w2s.latent_opd', 'w2s.latent_opd.preflight'):
        module = import_module(name)
        expected = root.joinpath(*name.split('.'))
        expected = expected.with_suffix('.py') if name.endswith('.preflight') else expected/'__init__.py'
        if Path(module.__file__).resolve() != expected:
            raise ValueError(f'shadowed package: {name}')
    return dict(root=str(root), version=actual['version'], git_sha=actual['git_sha'],
                file_count=len(actual['files']), package=import_module('w2s.latent_opd').__file__)


def check_sampler_route(env, sampler):
    """The environment flag alone is insufficient: compare the bound methods too."""
    if env.get('VLLM_USE_FLASHINFER_SAMPLER') != '0':
        raise ValueError('VLLM_USE_FLASHINFER_SAMPLER must be 0')
    if not callable(sampler.forward) or sampler.forward != sampler.forward_native:
        raise ValueError('V1 sampler did not bind forward_native')
    return 'forward_native'


@contextmanager
def _cpu_guard(attempts):
    """Scope Python driver/utility guards to this probe, including lazy imports."""
    load, spawn = ctypes.CDLL.__init__, subprocess.Popen.__init__

    def guarded_load(self, name, *args, **kwargs):
        if any(s in str(name).lower() for s in ('libcuda.so', 'nvcuda.dll', 'libnvidia-ml', 'nvml.dll')):
            attempts.append('driver_library')
            raise OSError('device library forbidden during CPU preflight')
        return load(self, name, *args, **kwargs)

    def guarded_spawn(self, args, *rest, **kwargs):
        if 'nvidia-smi' in str(args).lower():
            attempts.append('nvidia-smi')
            raise OSError('device utility forbidden during CPU preflight')
        return spawn(self, args, *rest, **kwargs)

    with patch.object(ctypes.CDLL, '__init__', guarded_load), patch.object(subprocess.Popen, '__init__', guarded_spawn):
        yield


def _record(receipt, name, module):
    receipt['modules'][name] = dict(file=str(Path(module.__file__).resolve()),
                                    version=str(module.__version__))


def _signature(receipt, name, obj, *params):
    sig = inspect.signature(obj)
    if not callable(obj) or not set(params) <= sig.parameters.keys():
        raise ValueError(f'incompatible signature: {name}')
    receipt['signatures'][name] = str(sig)


def _vllm(receipt):
    import vllm
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform

    _record(receipt, 'vllm', vllm)
    # Avoid automatic platform discovery. Exercise the installed sampler constructor,
    # simulating CUDA eligibility only; no FlashInfer JIT, LLM or sampler forward.
    fi = ModuleType('flashinfer')
    fi.sampling = ModuleType('flashinfer.sampling')
    try:
        fi.__version__ = metadata.version('flashinfer-python')
    except metadata.PackageNotFoundError:
        fi.__version__ = '0.0.0'
    with patch.object(vllm.platforms, '_current_platform', UnspecifiedPlatform()):
        from vllm import LLM, SamplingParams, envs
        _signature(receipt, 'SamplingParams', SamplingParams, 'allowed_token_ids', 'top_k', 'seed')
        _signature(receipt, 'LLM.apply_model', LLM.apply_model)
        inspect.signature(LLM.apply_model).bind(None, lambda model: None)
        params = SamplingParams(temperature=.7, top_p=.95, top_k=-1, seed=7, max_tokens=8,
                                allowed_token_ids=[1, 2], stop_token_ids=[2])
        if params.allowed_token_ids != [1, 2] or params.top_k != -1 or envs.VLLM_USE_FLASHINFER_SAMPLER is not False:
            raise ValueError('invalid sampling contract')
        with patch.dict(sys.modules, {'flashinfer': fi, 'flashinfer.sampling': fi.sampling}):
            from vllm.v1.sample.ops import topk_topp_sampler as op
            with (patch.object(op, 'current_platform', SimpleNamespace(is_cuda=lambda: True)),
                  patch.object(op, 'is_flashinfer_available', True), patch.object(op, 'flashinfer', fi, create=True)):
                receipt['sampler'] = check_sampler_route(os.environ, op.TopKTopPSampler())
                receipt['sampler_file'] = op.__file__
                with patch.object(op, 'envs', SimpleNamespace(VLLM_USE_FLASHINFER_SAMPLER=True)):
                    enabled = op.TopKTopPSampler()
                    if enabled.forward != enabled.forward_cuda:
                        raise ValueError('sampler route positive control failed')
                receipt['sampler_control'] = 'forward_cuda (simulated eligibility only)'


def check_runtime_contracts(*, require_vllm=False, env=None):
    """A missing optional deployment stack is reported, not certified by a mock."""
    settings = {**os.environ, **(env or {})}
    if settings.get('VLLM_USE_FLASHINFER_SAMPLER', '0') != '0':
        raise ValueError('VLLM_USE_FLASHINFER_SAMPLER must be 0')
    flags = dict(CUDA_VISIBLE_DEVICES='', VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0',
                 VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    receipt = dict(cuda_initialized=False, nvml_queried=False, run_started=False, run_created=False,
                   modules={}, signatures={}, missing=[], blocked=[], device_attempts=[], sampler=None)
    ninja = shutil.which('ninja', path=settings.get('PATH', os.defpath))
    receipt['ninja'] = dict(path=ninja, executable=bool(ninja and os.access(ninja, os.X_OK)))
    have_vllm = util.find_spec('vllm') is not None
    if not have_vllm:
        receipt['missing'].append('vllm')
        if require_vllm:
            receipt['blocked'].append('missing vllm')
    if not receipt['ninja']['executable']:
        receipt['missing'].append('ninja')
        if require_vllm or have_vllm:
            receipt['blocked'].append('missing executable ninja')
    def deny_cuda(*args, **kwargs):
        receipt['device_attempts'].append('torch.cuda._lazy_init')
        raise RuntimeError('CUDA initialization forbidden during CPU preflight')

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, flags))
        stack.enter_context(_cpu_guard(receipt['device_attempts']))
        for name in ('torch', 'transformers', 'scipy', 'sympy', 'vllm'):
            if name == 'vllm' and not have_vllm:
                continue
            try:
                if name == 'vllm':
                    _vllm(receipt)
                    continue
                module = import_module(name)
                _record(receipt, name, module)
                if name == 'torch':
                    for key, value in [('is_available', False), ('device_count', 0)]:
                        stack.enter_context(patch.object(module.cuda, key, return_value=value))
                    stack.enter_context(patch.object(module.cuda, '_lazy_init', deny_cuda))
                    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
                    _signature(receipt, 'fully_shard', fully_shard, 'module', 'mesh', 'mp_policy')
                    _signature(receipt, 'MixedPrecisionPolicy', MixedPrecisionPolicy, 'param_dtype', 'reduce_dtype')
                elif name == 'transformers':
                    for family in ('Qwen2', 'Qwen3'):
                        config, model = family+'Config', family+'ForCausalLM'
                        _signature(receipt, config, getattr(module, config), 'vocab_size', 'hidden_size')
                        _signature(receipt, model, getattr(module, model), 'config')
                    _signature(receipt, 'AutoTokenizer', module.AutoTokenizer)
                    _signature(receipt, 'AutoTokenizer.from_pretrained', module.AutoTokenizer.from_pretrained,
                               'pretrained_model_name_or_path')
                elif name == 'scipy':
                    from scipy.optimize import linprog
                    from scipy.stats import spearmanr
                    _signature(receipt, 'linprog', linprog, 'c', 'method')
                    _signature(receipt, 'spearmanr', spearmanr, 'a')
                else:
                    _signature(receipt, 'Symbol', module.Symbol, 'name')
            except Exception as exc:
                if isinstance(exc, ModuleNotFoundError):
                    receipt['missing'].append(exc.name)
                receipt['blocked'].append(f'{name}: {type(exc).__name__}: {exc}')
        if 'torch' in sys.modules:
            receipt['cuda_initialized'] = bool(getattr(sys.modules['torch'].cuda, '_initialized', False))
        if receipt['device_attempts'] or receipt['cuda_initialized']:
            receipt['blocked'].append('device isolation violated')
    receipt['ok'] = not receipt['blocked']
    return receipt
