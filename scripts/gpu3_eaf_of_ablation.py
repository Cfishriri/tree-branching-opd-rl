"""Single-card ALFWorld OF_s0 with a privileged frozen 8B self-teacher."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parents[1]))
from scripts import gpu1_eaf_opsd_only_ablation as single_card
from w2s.adopd_v6 import eaf_wave2
from w2s.musique_frontier_pi.supervisor import ROOT, require

NAME = 'eaf_of_gpu3_20261212_r01'
ROLE = eaf_wave2.OPSD_F_ROLE
GPUS = (3,)
TITLE = 'OF_s0_end_18_30'


def check_local_teacher(run, cfg):
    import torch
    from w2s.adopd_v6 import student

    class Tokenizer:
        eos_token_id = 0
        all_special_ids = [0]

        def encode(self, text, **kwargs):
            return list(map(ord, text))

        def decode(self, ids, **kwargs):
            return ''.join(chr(i) for i in ids if i)

        def convert_ids_to_tokens(self, ids):
            return list(map(chr, ids))

    tokenizer = Tokenizer()
    model = torch.nn.Linear(1, 128, bias=False).eval()
    with torch.no_grad():
        model.weight[:, 0].copy_(torch.linspace(-1, 1, 128))
    disabled = False

    @contextmanager
    def disable_adapter():
        nonlocal disabled
        require(not model.training and torch.is_inference_mode_enabled(), 'Teacher inference mode')
        disabled = True
        try:
            yield
        finally:
            disabled = False

    def hidden(prompt, raw, rows):
        require(prompt == ([1, 2] if disabled else [1]), 'Invalid teacher/student scoring prompt')
        return torch.full((len(rows), 1), 1. if disabled else -1.)

    def backbone(input_ids, **kwargs):
        require(disabled and input_ids.tolist()[0][:2] == [1, 2], 'Invalid teacher proposal context')
        return SimpleNamespace(last_hidden_state=torch.ones((*input_ids.shape, 1)))

    model.disable_adapter = disable_adapter
    policy = SimpleNamespace(model=model, base=SimpleNamespace(model=backbone), tokenizer=tokenizer,
                             hidden=hidden, project=model, weight=model.weight, eos={0})
    client, query = eaf_wave2.training_teacher(run, policy, ROLE, cfg['contract'])
    turn = student.Turn([1], [1, 2], [97], [0.], (0,), True, 'look', None, 0, 0, 0, False, True)
    score = student.score_turn(policy, query, turn)['disagreement']
    reply = eaf_wave2.local_frozen_self_proposer(policy).propose_action(
        0, 0, prompt=turn.privileged, thought_prefix=[], legal_commands=['look', 'open door'], excluded_command='look')
    require(client is None and score > 0 and reply['command'] == 'open door' and reply['action_rows']
            and not disabled and not model.training, 'OF_s0 local scoring/proposal preflight failed')
    return dict(disagreement=score, command=reply['command'], teacher_gen_tokens=reply['teacher_gen_tokens'], ipc=False)


def preflight(cfg, gpu):
    import torch
    run = ROOT / 'runs' / NAME
    rows = single_card.verified_baseline(cfg)
    checks = check_local_teacher(run, cfg)
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    print(json.dumps(dict(cpu_preflight='passed', cuda_initialized=False, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          commit=cfg['git_commit_sha'], student_gpu=gpu, process_title=TITLE, r06_sha256=cfg['r06_sha256'],
                          baseline_rows=len(rows), baseline_won=sum(r['won'] for r in rows), local_teacher=checks,
                          scratch=os.environ['TMPDIR'], run_started=(run / 'status.json').exists())), flush=True)


def main():
    single_card.main(name=NAME, role=ROLE, gpus=GPUS, title=TITLE, entry=ENTRY, check=preflight)


if __name__ == '__main__':
    main()
