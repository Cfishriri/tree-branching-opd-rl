from types import SimpleNamespace as NS

from scripts import gpu02_complete_3bench_ablations as chain
from w2s.adopd_v6 import ipc, student
from w2s.adopd_v6.optimization import gate_error


def test_scienceworld_root_gate():
    row = dict(tokens=160_000, forest=16, batch=8, updated=True, changed=True, g_D=1., g_R=1.,
               weight=1., ratio=1., action_rows=8, opd_rows=8, forbidden_rows=0)
    assert gate_error(row, 8, benchmark='scienceworld', fork_mode='root') is None
    assert gate_error(row, 8, benchmark='scienceworld')
    assert gate_error(row, 7, benchmark='scienceworld', fork_mode='root')
    assert gate_error(dict(row, opd_rows=7), 8, benchmark='scienceworld', fork_mode='root')


def test_remote_arms_and_teacher_owner(tmp_path, monkeypatch):
    clients = []
    monkeypatch.setattr(student, 'Client', lambda path, contract, name: clients.append((path, name)))
    for role in chain.REMOTE:
        name, _, privileged, _ = chain.ARMS[role]
        student.remote_teacher(tmp_path / role, {}, name, privileged=privileged, teacher_run=tmp_path / chain.TEACHER)
    assert clients == [(tmp_path / 'teacher32b/ipc/t.sock', name) for name in ('scienceworld', 'scienceworld', 'musique')]
    request = dict(version=ipc.VERSION, benchmark='supervisor', forest=-1, turn=-1, request_id='id', op='done',
                   run_id='run', tokenizer_sha='tokenizer', model_sha='model')
    assert ipc.validate(request, {}, ipc.VOCAB) == ipc.metadata(request)


def test_immediate_first_arm_and_shared_teacher_fault_isolation(tmp_path, monkeypatch):
    teacher_run = tmp_path / chain.TEACHER
    teacher_run.mkdir()
    monkeypatch.setattr(chain, 'RUN', tmp_path)
    monkeypatch.setattr(chain, 'verify', lambda _: None)
    monkeypatch.setattr(chain, 'prior_exited', lambda: tick[0] >= 2)
    monkeypatch.setattr(chain.time, 'sleep', lambda _: tick.__setitem__(0, tick[0] + 1))
    monkeypatch.setattr(chain.Path, 'is_socket', lambda p: p == teacher_run / 'ipc/t.sock')
    processes, trace, tick = {}, [], [0]

    def done():
        assert all(role in processes for role in chain.REMOTE)
        trace.append(('done', 0, tick[0]))
        processes[chain.TEACHER].rc = 0

    def launch(_, role, gpu):
        assert set(chain.GPUS) == {0, 2} and gpu in chain.allowed_gpus(role)
        child = processes[role] = NS(pid=100 + len(trace), rc=None)
        child.poll = lambda: child.rc
        trace.append((role, gpu, tick[0]))
        if role == chain.TEACHER:
            (teacher_run / 'teacher.ready').touch()
        else:
            child.rc = int(role == chain.REMOTE[0])
        return child

    def health(run, _):
        assert run == teacher_run
        trace.append(('health', 0, tick[0]))

    def client(path, contract, name):
        assert path == teacher_run / 'ipc/t.sock' and name == 'supervisor'
        return NS(done=done)

    monkeypatch.setattr(chain, 'launch', launch)
    monkeypatch.setattr(chain, 'health', health)
    monkeypatch.setattr(chain, 'Client', client)
    chain.supervise(None, dict(git_commit_sha='test', contract={}))
    assert trace[0] == (chain.FIRST, 2, 0) and trace[1] == (chain.TEACHER, 0, 2)
    assert [(role, gpu) for role, gpu, _ in trace[2:]] == [
        ('health', 0), *((role, 2) for role in chain.REMOTE), ('done', 0), (chain.LAST, 0)]
    assert chain.read(tmp_path / 'status.json')['phase'] == 'finished_with_failures'
