from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
from peft import get_peft_model_state_dict

from scripts.w2s_delta_queue import Queue, simulate, title
from w2s.w2s_delta import engine, evaluation
from w2s.w2s_delta.assets import Exclusions, key
from w2s.w2s_delta.common import JOBS, atomic, read, stop
from w2s.w2s_delta.engine import adapter, save, restore, update
from w2s.w2s_delta.evaluation import generate
from w2s.w2s_delta.objective import bridge, losses, output, relational, states, vector, unit
from w2s.w2s_delta.report import report
from w2s.w2s_delta.tokens import contract, paired, prompt


def test_heldout_edits():
    index = Exclusions()
    index.add(key('1. How many six-digit numbers are there in which all digits are odd?'))
    assert index.near(key('How many six-digit numbers are there in which all digits are odd? Give only the answer.'))
    assert not index.near(key('How many ways can two teams draw an even number of cards?'))


def test_real_token_bytes():
    folder = Path('tmp/wdelta_fixtures')
    if not folder.exists():
        pytest.skip('requires public tokenizer fixtures')
    c = contract({'S0':folder/'S0', 'W0':folder/'W0', 'W+':folder/'W0'})
    assert c.info['coverage'] == 1 and c.info['byte_tokens'] == 151643
    assert c.translate([151667, 151668, 151645]) == [151648,151649,151643]
    with pytest.raises(ValueError):
        c.translate([151643])
    words = '中文数学 α + β = 7.\n'
    x = c.tok['S0'].encode(words, add_special_tokens=False)
    for i in range(len(x)+1):
        assert c.translate(x[:i]) == c.translate(x)[:i]
    assert c.tok['W0'].decode(c.translate(x)) == words
    p, q = paired(c, words.strip())
    assert len(p[1]) == len(q[1]) and len(p[1]) > 0
    assert all(t.decode(prompt(t, words.strip())[0]).count('<think>') == 1 for t in c.tok.values())


def test_zero_and_direction():
    torch.manual_seed(1)
    x,z = torch.randn(2, 11, 16)
    eye = torch.eye(16)
    assert vector([x,x,z,z], (eye,eye)) == relational([x,x,z,z],3) == 0
    assert torch.allclose(vector([x,z,x,x], (eye,eye)), (unit(x)-unit(z)).square().sum(1).mean())
    diag = torch.zeros(2,3)
    assert relational([x,z,x,z],3,diag) == 0 < relational([x,z,z,x],3)
    assert diag[:,0].tolist() == [24,28] and diag[:,1].sum() == 0 and diag[:,2].min() > 0
    assert relational([x,z,x,z.roll(2,0)],3) > 0
    head = torch.randn(32,16)
    d, r, kl, used = output((x,x,z,z),(head,head,head), (torch.arange(32),)*2,1., True, 4)
    assert d == r == kl == 0 and used == 2


def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    def model(is_student):
        cfg, cls = (Qwen3Config,Qwen3ForCausalLM) if is_student else (Qwen2Config,Qwen2ForCausalLM)
        size = 24 if is_student else 16
        return cls(cfg(vocab_size=64, hidden_size=size, num_attention_heads=2, num_key_value_heads=1,
                       head_dim=size//2, num_hidden_layers=4, intermediate_size=48,
                       bos_token_id=1,eos_token_id=2,pad_token_id=0)).eval().requires_grad_(False)
    models = (model(False),model(False),adapter(model(True), rank=4))
    maps = [bridge(torch.randn(48,16),torch.randn(48,24),8) for _ in range(3)]
    samples = [(([1,3,4],[1]),([1,4],[1]),[8,9,7,2]), (([1,6],[1]),([1,7],[1]),[7,5,2])]
    return models, SimpleNamespace(translate=list), samples, (torch.arange(64),)*2, maps


def test_real_backprop_and_causality():
    models,c,samples,actions,maps = tiny()
    student = models[-1]
    d,a,b,_ = losses(models,c,samples,actions,1.,'bridge_calib',maps)
    for loss in (a,b,d):
        params = [p for p in student.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        assert sum(g.norm() for g in grads if g is not None) > 0
    with torch.no_grad():
        x, y = states(student, [samples[0][0]]*2, [[3,4,5,6],[3,4,7,8]])
        torch.testing.assert_close(x[0][:3],y[0][:3])
        assert not torch.equal(x[0][3],y[0][3])
    out = generate(student,SimpleNamespace(pad_token_id=0,eos_token_id=2),[[1,4],[1]],[],3,41)
    assert len(out) == 2 and all(0 < len(row) <= 3 for row in out)


def test_latent_excludes_markers_but_output_trains_eos():
    models,c,samples,actions,maps = tiny()
    c.info = {'think_close_eos': {'S0':[3,4,2], 'W0':[3,4,2]}}
    prompts = [samples[0][0]]*2
    short, only = states(models[-1], prompts, [[3,7,4,2],[2]], controls=[3,4,2])
    assert len(short[0]) == 4 and len(short[1][0]) == 1 and len(short[2][0]) == 2
    assert len(only[0]) == 1 and len(only[1][0]) == 0 and len(only[2][0]) == 1
    one = [(samples[0][0], samples[0][1], [2])]
    d,a,b,_ = losses(models,c,one,actions,1.,'bridge_calib',maps)
    assert a.item() == b.item() == 0 and torch.isfinite(d)


def test_same_update_and_recovery(tmp_path):
    results = []
    for role in ('D','CR','CA','J'):
        models,c,samples,actions,maps = tiny()
        model = models[-1]
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad))
        ledger = restore(tmp_path,model,opt,'commit',role)
        stats = update(models,c,samples,actions,role,maps,float(role == 'CA'),ledger,opt)
        assert stats['grad'] > 0
        if role == 'CA':
            assert stats['first_microbatch_ratio'] > 0
        if role == 'CR':
            assert stats['prompt_to_answer']['layer_pairs'] == 6
            assert stats['within_answer'] == dict(layer_pairs=0, error_rms=None, signal_rms=None)
        results.append(get_peft_model_state_dict(model))
    for k in results[0]:
        assert torch.equal(results[0][k],results[1][k])
    save(tmp_path,model,opt,ledger)
    new = tiny()[0][-1]
    other = torch.optim.AdamW((p for p in new.parameters() if p.requires_grad))
    assert restore(tmp_path,new,other,'commit',role) == ledger
    assert len(other.state) == len(opt.state) > 0
    assert all(torch.equal(v,results[-1][k]) for k,v in get_peft_model_state_dict(new).items())


def test_queue_and_stop(tmp_path):
    sim = simulate()
    assert sim['state'] == 'DONE' and sim['first_wave'] == ['bridge_calib', 'D', 'J', 'ref_W0']
    assert JOBS == ('bridge_calib','D','CR','CA','J','ref_W0','ref_W+','ref_S0')
    assert all('_end_' not in title(k) and len(title(k).encode()) <= 15 for k in (*JOBS,'queue'))
    assert title('ref_W+') == 'w2s_ref_Wp' and title('bridge_calib') == 'w2s_bridge'
    rows = iter([dict(uuid='a',used=0,pids=[4]),dict(uuid='b',used=0,pids=[]),dict(uuid='b',used=0,pids=[7])])
    closed = []
    q = Queue([0,1],lambda _:next(rows),lambda *_:pytest.fail('busy GPU'),lambda _:True,lambda u:u,closed.append)
    q.tick()
    assert closed == ['b'] and q.tick(True) and q.state['state']=='STOPPED'
    (tmp_path/'STOP').touch()
    with pytest.raises(InterruptedError):
        stop(tmp_path)


def test_failed_bridge_only_blocks_latent():
    launched = []
    def start(job, *_):
        launched.append(job)
        return SimpleNamespace(pid=19, poll=lambda: int(job == 'bridge_calib'))
    q = Queue([1],lambda _:dict(uuid='a',used=0,pids=[]),start,lambda _:True,lambda u:u,lambda _:None)
    for _ in range(7):
        q.tick()
    assert launched == ['bridge_calib','D','J','ref_W0','ref_W+','ref_S0']
    assert q.state['state'] == 'FAILED' and not q.pending and not q.held
    assert all(q.state['jobs'][j]['state'] == 'BLOCKED' for j in ('CR','CA'))


def test_calibration_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, 'RUN', tmp_path)
    for role in ('D', 'J'):
        assert engine.calibration_for(role, 'sha') == (0., None)
    p = tmp_path/'bridge_calib'
    atomic(p/'complete.json', dict(sha='sha', weights=dict(CR=2., CA=3.)))
    assert engine.calibration_for('CR','sha') == (2., None)
    with pytest.raises(ValueError, match='Wrong calibration'):
        engine.calibration_for('CA','other')
    monkeypatch.setattr(torch,'load',lambda path, **kw: path)
    assert engine.calibration_for('CA','sha') == (3., p/'bridge.pt')


def test_reuse_w0_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'CACHE', tmp_path)
    monkeypatch.setattr(evaluation, 'PANELS', {'dev':(8192,1)})
    path = tmp_path/'ref_scores/W0'
    atomic(tmp_path/'dev.json', [dict(id=i) for i in range(16)])
    atomic(path/'dev-0-0.json', [dict(id=i, correct=True, tokens=3, truncated=False) for i in range(16)])
    scores = evaluation.evaluate(path, None, None, [])
    assert scores['dev']['pass1'] == 1 and (path/'scores.json').is_file()


def test_partial_report(tmp_path):
    panels = {k:dict(scores={'a':1.,'b':0.},pass1=.5) for k in ('dev','math500','aime24','aime25','human')}
    jobs = {j:dict(state='DONE') for j in ('D','CR','CA')}
    state = dict(state='RUNNING',sha='1',jobs=jobs)
    for job in jobs:
        atomic(tmp_path/job/'final/scores.json', panels)
        for mark in (25,50,75):
            atomic(tmp_path/job/f'dev_{mark}/scores.json', panels)
    report(tmp_path,state)
    summary = read(tmp_path/'report.json')
    assert set(summary['paired']) == {'CR vs D','CA vs D'} and 'strict_w2s_dev' not in summary
    for model_key in ('W+','S0','W0'):
        atomic(tmp_path/'ref_scores'/model_key/'scores.json', panels)
        report(tmp_path,state)
    assert read(tmp_path/'report.json')['paired']['W+ vs W0']['dev']['pp'] == 0
    assert not read(tmp_path/'report.json')['strict_w2s_dev']
    assert (tmp_path/'report.md').is_file() and not list(tmp_path.rglob('*.part'))
