"""Synthetic mechanism checks, not evidence about the trained D0/L0 models."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import weakref

import pytest
import torch

from w2s.latent_opd import dynamic_ot as ot, preflight, transport
from w2s.latent_opd.spec import Protocol


def test_protocol_defaults_roundtrip_and_release():
    p = Protocol()
    assert (p.thinking, p.answer) == ('model_default', 'boxed')
    assert p.dynamic_ot_steps == (0, 50, 100, 150, 200, 300)
    assert Protocol(**json.loads(json.dumps(asdict(p)))) == p
    pin = dict(split_id='a', revisions={'qwen4': 'b'}, implementation='c')
    assert len({x.science_id(**pin) for x in (p, replace(p, answer='dapo_answer'),
                                             replace(p, dynamic_ot_steps=(0, 300)))}) == 3
    for invalid in ((), (0, 0), (0, -1), (2, 1), (0, True), (0, 1.), '50', None):
        with pytest.raises(ValueError):
            replace(p, dynamic_ot_steps=invalid)
    manifest = preflight.build_release_manifest(Path(__file__).resolve().parents[1], version='audit')
    assert 'w2s/latent_opd/dynamic_ot.py' in manifest['files']


def _rows(seed=4, teachers=6, students=6):
    gen = torch.Generator().manual_seed(seed)
    for n in (12, 17, 14):
        yield tuple(torch.randn(layers, n, h, generator=gen, dtype=torch.float64)
                    for layers, h in [(teachers, 9), (teachers, 9), (students, 9)])


def _initial(rows):
    stats = transport.StreamingCKA(len(rows[0][0]), len(rows[0][2]))
    for base, _, student in rows:
        stats.add(base, student, block=5)
    return transport.layer_plan(stats)


def _audit(rows, frozen, step=0, arm='D0', source='fixed_cal'):
    return ot.audit_dynamic_ot(rows, initial_plan_w0=frozen, step=step, arm=arm,
                               trajectory_source=source, block=5)


def test_streaming_lifetime_step_zero_and_bands():
    rows = list(_rows(teachers=4, students=7))
    frozen = _initial(rows)
    original = frozen.probability.clone()

    def one_shot():
        for row in rows:
            triple = tuple(t.clone() for t in row)
            refs = [weakref.ref(t) for t in triple]
            yield triple
            del triple
            assert all(ref() is None for ref in refs)

    first = _audit(one_shot(), frozen)
    second = _audit(rows, frozen.probability.tolist())
    assert first.pop('wall_seconds') >= 0 and second.pop('wall_seconds') >= 0
    assert first == second and first['trajectories'] == 3
    assert first['drift_l1_w0'] == first['drift_tv_w0'] == first['frozen_plan_obj_gap'] == 0
    assert first['frozen_plan_excess_cost'] == 0 and torch.equal(original, frozen.probability)
    for name, start, end in [('shallow', 1, 2), ('middle', 3, 4), ('deep', 5, 7)]:
        values = []
        for view in ('w0', 'wplus'):
            item = first[f'cka_{view}_bands'][name]
            assert (item['first_layer'], item['last_layer']) == (start, end)
            p, cka = [torch.tensor(first[k+'_'+view], dtype=torch.float64)[:, start-1:end]
                      for k in ('plan', 'cka')]
            values.append(((p*cka).sum()/p.sum()).item())
            assert item['mean'] == pytest.approx(values[-1], abs=1e-14)
        assert first['cka_wplus_minus_w0_bands'][name]['mean'] == pytest.approx(values[1]-values[0])


@pytest.mark.parametrize('seed', [6, 9, 11])
def test_signed_linear_and_nonnegative_optimality_gaps(seed):
    rows = list(_rows(seed, 4, 6))
    frozen = _initial(list(_rows(5, 4, 6))).probability
    record = _audit(rows, frozen, 50, source='on_policy')
    cost = transport.layer_cost(torch.tensor(record['cka_w0'], dtype=torch.float64))
    p = torch.tensor(record['plan_w0'], dtype=torch.float64)

    def objective(x):
        return ((x*cost).sum()+.05*(x*(x*x.numel()).log()).sum()).item()

    assert record['drift_tv_w0'] == pytest.approx((frozen-p).abs().sum().item()/2)
    assert record['frozen_plan_obj_gap'] == pytest.approx(objective(frozen)-objective(p), abs=1e-12)
    assert record['frozen_plan_obj_gap'] >= -1e-12 and record['exact_lp_excess_cost'] >= -1e-12
    assert record['frozen_plan_excess_cost'] == pytest.approx(record['frozen_plan_cost_w0']-record['ot_cost_w0'])
    # Sparse feasible LP optimum beats the regularized plan in linear cost only.
    sparse = _audit(rows, transport.exact_plan(cost), 50)
    assert sparse['frozen_plan_excess_cost'] < 0 < sparse['frozen_plan_obj_gap']
    assert sparse['exact_lp_excess_cost'] == pytest.approx(0., abs=1e-12)


def test_mechanism_comparison_and_publication(tmp_path, monkeypatch):
    rows = list(_rows())
    frozen = _initial(rows)

    def moved(first):
        for base, plus, student in rows:
            update = student.clone()
            update[first:] += .9*plus[first:]
            yield base, plus, update

    direct = [_audit(rows, frozen), _audit(moved(5), frozen, 300)]
    latent = [_audit(rows, frozen, arm='L0'), _audit(moved(2), frozen, 300, 'L0')]
    summary = ot.compare_dynamic_ot(reversed(direct), latent)
    start, end = summary['series']
    assert start['step'] == 0 and end['step'] == 300
    assert set(start['delta_cka_wplus_l_minus_d'].values()) == {0.}
    for band in ('middle', 'deep'):
        assert end['delta_cka_wplus_l_minus_d'][band] > 0
    assert end['ot_cost_wplus_l_minus_d'] == end['delta_ot_cost_wplus_l_minus_d'] < 0
    for arm, records in [('D0', direct), ('L0', latent)]:
        for metric in ('drift_tv_w0', 'exact_lp_excess_cost'):
            assert summary['peaks'][arm]['max_'+metric] == max(x[metric] for x in records)
    assert summary['dynamic_re_ot']['review_recommended'] and not summary['dynamic_re_ot']['automatic_trigger']
    calls = []
    from w2s.latent_opd import eval_runner
    replace_file = eval_runner.os.replace

    def observe(src, dst):
        assert src.suffix == '.part' and src.parent == dst.parent and src.stat().st_size > 0
        calls.append(dst.name)
        replace_file(src, dst)

    monkeypatch.setattr(eval_runner.os, 'replace', observe)
    ot.publish_dynamic_ot(tmp_path, summary)
    assert calls == ['dynamic_ot.json', 'dynamic_ot.md'] and not list(tmp_path.glob('*.part'))
    assert json.loads((tmp_path/'dynamic_ot.json').read_bytes()) == summary
    text = (tmp_path/'dynamic_ot.md').read_text(encoding='utf8')
    assert all(word in text for word in ('fixed_cal', 'D0', 'L0', 'middle', 'deep', 'LP excess', '300'))


def test_on_policy_separate_baselines_and_alignment_failures():
    rows = list(_rows())
    plan = _initial(rows)
    d0 = _audit(rows, plan, source='on_policy')
    l0 = _audit(_rows(21), plan, arm='L0', source='on_policy')
    direct = [d0, dict(d0, step=50)]
    latent = [l0, dict(l0, step=50)]
    summary = ot.compare_dynamic_ot(direct, latent, trajectory_source='on_policy')
    assert not summary['dynamic_re_ot']['review_recommended']
    for row in summary['series']:
        assert row['ot_cost_wplus_l_minus_d'] != 0 and row['delta_ot_cost_wplus_l_minus_d'] == 0
        assert set(row['delta_cka_wplus_l_minus_d'].values()) == {0.}
    for a, b, source in [(direct, latent, 'bad'), (direct, latent, 'fixed_cal'),
                         (direct[1:], latent[1:], 'on_policy'), (direct, latent[:1], 'on_policy'),
                         (direct, [l0, dict(latent[1], initial_plan_id='other')], 'on_policy'),
                         (direct, latent+[l0], 'on_policy'), (latent, direct, 'on_policy')]:
        with pytest.raises(ValueError):
            ot.compare_dynamic_ot(a, b, trajectory_source=source)
    with pytest.raises(ValueError):
        _audit(rows, plan, source='bad')
    with pytest.raises(ValueError):
        _audit(rows, plan, 25)
    with pytest.raises(ValueError):
        _audit(rows, plan.probability.roll(1, 0)*.5)
    with pytest.raises(ValueError, match='no valid CKA'):
        _audit([], plan)
    zeros = tuple(torch.zeros_like(t) for t in rows[0])
    record = _audit([zeros, *rows], plan)
    assert record['degenerate_w0'] == record['degenerate_wplus'] == 36
    assert record['drift_tv_w0'] == 0 and record['trajectories'] == 4
