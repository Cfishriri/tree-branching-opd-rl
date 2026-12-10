import ast
import builtins
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from scripts import gpu0_eaf_e_parallel_r07 as mod


def test_ast_no_undefined_symbols():
    src = Path('scripts/gpu0_eaf_e_parallel_r07.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    defined = set(dir(builtins)) | {'__file__', '__name__'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            args = node.args
            for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                defined.add(a.arg)
            if args.vararg:
                defined.add(args.vararg.arg)
            if args.kwarg:
                defined.add(args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for a in node.names:
                defined.add(a.asname or a.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                defined.add(a.asname or a.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (loaded - defined), f'Undefined: {sorted(loaded - defined)}'


def test_titles_compact_and_clear():
    for role in mod.E_ROLES:
        t = mod.title_for(role)
        assert t.startswith(f'eaf_{role}_')
        assert '1211_0400' in t
        assert len(t.encode('utf-8')) <= 36


def test_stop_r07_triggers_only_at_restoring_E(tmp_path):
    r07 = tmp_path / 'r07'
    r07.mkdir()
    (r07 / 'status.json').write_text(json.dumps(dict(phase='running_A_s1_and_F_s1')), encoding='utf-8')
    notes = []
    ev = threading.Event()
    t = threading.Thread(target=mod.stop_r07_after_af, args=(r07, ev, notes.append), daemon=True)
    t.start()
    assert not (r07 / 'STOP').exists()
    (r07 / 'status.json').write_text(json.dumps(dict(phase='restoring_E')), encoding='utf-8')
    t.join(timeout=5.0)
    assert (r07 / 'STOP').is_file()
    assert notes == ['stopped_r07_at_restoring_E']
