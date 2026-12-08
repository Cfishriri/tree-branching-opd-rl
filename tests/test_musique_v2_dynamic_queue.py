"""Focused CPU regression for restoring the live MuSiQue V2 queue."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import sys


SCRIPT = Path(os.environ.get('MSQV2_QUEUE_SCRIPT',
                            Path(__file__).resolve().parents[1] / 'scripts/musique_v2_dynamic_queue.py'))
SPEC = importlib.util.spec_from_file_location('dynamic_queue', SCRIPT)
queue = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {'fcntl': Mock()} if os.name == 'nt' else {}):
    SPEC.loader.exec_module(queue)


class QueueResume(unittest.TestCase):
    def test_gated_arm_dispatch_and_legacy_restore(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            cfg = dict(slots=[dict(slot_id=arm) for arm in ('G1_PR', 'G3_A', 'G3_B', 'G3_C')],
                       gpu_uuids=['gpu3'])
            queue.dump(run / 'config.json', cfg)
            queue.dump(run / 'hard_panel.json', {})
            for slot in range(4):
                queue.dump(run / f'hard_slot_{slot}.json', {})

            launched = []

            def launch(_run, phase, _slot, label, _uuid):
                launched.append(label)
                (run / f'{phase}_{label}.log').touch()
                marker = 'delivery_gate_failed' if label == 'G3_B' else 'eval'
                queue.dump(run / f'{label}_{marker}.json', {})
                return Mock(pid=len(launched), **{'poll.return_value': 0})

            gpu = dict(index=3, uuid='gpu3', foreign=[], util=0, free_mib=80000, total_mib=80000)
            with (patch.object(queue, 'gpu_snapshot', return_value=[gpu]),
                  patch.object(queue, 'launch_child', side_effect=launch),
                  patch.object(queue.signal, 'signal'), patch.object(queue.time, 'sleep')):
                queue.dispatch(run)

            remaining = ['G1_PR', 'G3_A', 'G3_C']
            self.assertEqual(launched, ['G3_B', *remaining])
            status = queue.read(run / 'dynamic_status.json')
            self.assertEqual(status['gated_arms'], ['G3_B'])
            self.assertEqual(status['completed_arms'], remaining)
            self.assertEqual(status['phase'], 'completed_with_gated_arms')
            self.assertEqual(status['failed'], [])
            self.assertFalse((run / 'first_failure.json').exists())

            for arm in remaining:
                (run / f'{arm}_eval.json').unlink()
                (run / f'train_{arm}.log').unlink()
            legacy = dict(phase='train', label='G3_B', exit_code=0, retry=False)
            queue.dump(run / 'first_failure.json', legacy)
            queue.dump(run / 'dynamic_status.json', dict(failed=[legacy]))
            hard, arms, done, state = queue.restore(run, cfg)
            self.assertEqual((hard, arms, done), ([], remaining, []))
            self.assertEqual(state['gated_arms'], ['G3_B'])
            self.assertEqual(state['failed'], [])
            self.assertEqual(queue.read(run / 'first_failure.json'), legacy)

    def test_resume_and_aliases(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            cfg = {'index': path, 'panel_seed': 123}
            public = {f'{hop}hop_{index}': 'q' for hop in (3, 4) for index in range(40)}
            queue.dump(run / 'dev_public.json', public)
            queue.dump(run / 'dev_sealed.json', {qid: {'answers': ['gold']} for qid in public})
            queue.dump(run / 'main_panel.json', [])
            by_hop = queue.hard_candidates(public, [], cfg['panel_seed'])

            def write_shard(slot):
                for hop, ids in by_hop.items():
                    for ordinal in range(slot, len(ids), 4):
                        queue.append(run / f'hard_raw_{slot}.jsonl', dict(
                            hop=hop, ordinal=ordinal, id=ids[ordinal], responses=[{'answer': None}] * 4))
                queue.dump(run / f'hard_slot_{slot}.json', {})

            for slot in range(3):
                write_shard(slot)
            scored = run / 'hard_preselection_scored.jsonl'
            queue.append(scored, dict(hop=3, ordinal=0, id=by_hop[3][0], k_pre=0))
            with scored.open('ab') as stream:
                stream.write(b'{"hop":')
            queue.dump(run / 'G1_PR_eval.json', {})

            hard, arms, done, freeze = queue.restore(run, cfg)
            self.assertEqual((hard, arms, done), ([3], ['G3_B', 'G3_A', 'G3_C'], ['G1_PR']))
            self.assertEqual(freeze['cursor'], {3: 3, 4: 3})
            self.assertEqual(freeze['chosen'], {hop: ids[:3] for hop, ids in by_hop.items()})
            self.assertEqual(len(queue.load_pending(scored, 0)[1]), 60)
            original = scored.read_bytes()
            queue.restore(run, cfg)
            self.assertEqual(scored.read_bytes(), original)

            write_shard(3)
            freeze['done_slots'].add(3)
            self.assertTrue(queue.update_hard_freeze(run, cfg, freeze))
            self.assertEqual(queue.restore(run, cfg)[0], [])
            self.assertEqual(queue.read(run / 'hard_panel.json')['ids'], by_hop[3] + by_hop[4])
            keys = [(row['hop'], row['ordinal']) for row in queue.load_pending(scored, 0)[1]]
            self.assertEqual(len(keys), 80)
            self.assertEqual(len(set(keys)), 80)
            aliases = ('msqv2-g1pr', 'msqv2-g3a', 'msqv2-g3b', 'msqv2-g3c')
            for slot, alias in enumerate(aliases):
                self.assertEqual(queue.worker_names('train', slot), (alias, alias))
                self.assertEqual(queue.worker_names('hard', slot), ('msqv2-hard', f'musique_v2_hard_{slot}'))


if __name__ == '__main__':
    unittest.main()
