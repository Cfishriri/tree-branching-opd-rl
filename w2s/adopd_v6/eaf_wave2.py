"""CPU-testable policy helpers for the E/A/F validation wave."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import time
from types import SimpleNamespace

from w2s.musique_frontier_pi.data import dump, read
from . import eaf_records
from .action import ACTION, parse_action
from .ipc import EAF_CLIENTS, FORK_GRPO_CLIENT, NOPRIV_CLIENT, P1F_HARD_GATE_CLIENT


def action_line(command):
    return f'Action: {command}'


def candidate_trie(tokenizer, legal_commands, excluded_command, eos_token_id=None, max_tokens=96):
    candidates = [command for command in legal_commands
                  if command.casefold() != excluded_command.casefold()]
    if not candidates:
        return {}, None
    trie, admitted = {}, []
    for command in candidates:
        ids = tokenizer.encode(action_line(command), add_special_tokens=False)
        if eos_token_id is not None:
            ids = [*ids, eos_token_id]
        if len(ids) > max_tokens:
            continue
        admitted.append(command)
        node = trie
        for token in ids:
            node = node.setdefault(token, {})
        node[None] = command
    return trie, admitted or None


def constrained_greedy(step_logits, trie):
    """Greedy decode through a token trie; step_logits receives generated IDs."""
    generated, node = [], trie
    while node and None not in node:
        logits = step_logits(generated)
        token = max((token for token in node if token is not None), key=lambda item: logits[item])
        generated.append(token)
        node = node[token]
    if None not in node:
        raise ValueError('Constrained decoding did not reach a complete command')
    return node[None], generated


def branch_advantages(rewards):
    if len(rewards) != 4:
        raise ValueError('Arm F requires four leaf rewards')
    blind_mean = (rewards[0] + rewards[1]) / 2
    intervention_mean = (rewards[2] + rewards[3]) / 2
    return ([rewards[0] - blind_mean, rewards[1] - blind_mean, 0.0, 0.0],
            [0.0, 0.0, rewards[2] - intervention_mean, rewards[3] - intervention_mean],
            intervention_mean - blind_mean)


def intervention_rl_mask(turn):
    if getattr(turn, 'is_teacher_intervention', False):
        return 0
    return 1


def assert_rl_eligible(turn):
    assert not getattr(turn, 'is_teacher_intervention', False), \
        'Teacher intervention tokens cannot enter the RL loss'


def conversion_counts(rewards):
    qualifying = rewards[0] == 0 and rewards[1] == 0
    rescued = qualifying and rewards[2] + rewards[3] >= 1
    return int(qualifying), int(rescued)


def conversion_rate(qualifying, rescued):
    return rescued / qualifying if qualifying else 0.0


def intervention_objective(logp, q, *, delta, lambda_f=1.0):
    """Return rowwise forward KL and contrast-amplified intervention weight."""
    forward_kl = (q.exp() * (q - logp)).sum(-1)
    return forward_kl, max(0.0, delta) * lambda_f


WAVE2_CHAIN = EAF_CLIENTS
OPSD_ROLE = 'O_s0'
OPSD_F_ROLE = 'OF_s0'
DYN_OPSD_ROLE = 'dyn_O_s0'
DYN_OPSD_ROOT_ROLE = 'dyn_OR_s0'
DYN_OPSD_F_ROLE = 'dyn_OF_s0'
DYNAMIC_ROLES = (DYN_OPSD_ROLE, DYN_OPSD_ROOT_ROLE, DYN_OPSD_F_ROLE)


def validate_gpu_plan(gpus):
    if len(gpus) != 2 or len(set(gpus)) != 2 or any(type(i) is not int or i < 0 for i in gpus):
        raise ValueError('Select two different physical GPU indices')


def splice(policy, client, trunk, siblings, fork):
    turn = trunk.turns[fork]
    if turn.has_facts and turn.privileged == turn.blind:
        raise ValueError('Teacher intervention requires privileged evidence')
    legal = list(siblings[1].current.legal)
    if not turn.valid or not any(cmd.casefold() != turn.command.casefold() for cmd in legal):
        return
    decode = lambda ids: policy.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    match = ACTION.search(decode(turn.raw))
    if not match:
        raise ValueError('Fork Action delimiter missing')
    # Keep the sampled thought IDs unmodified, including its line break. A
    # boundary-spanning token cannot be split into an unrelated token ID.
    prefix = []
    for i in range(1, len(turn.raw) + 1):
        if len(decode(turn.raw[:i])) > match.start():
            break
        prefix = turn.raw[:i]
    reply = client.propose_action(trunk.forest, fork, prompt=turn.privileged, thought_prefix=prefix,
                                  legal_commands=legal, excluded_command=turn.command)
    if reply['no_deviation']:
        return
    raw = prefix + reply['raw_ids']
    parsed = parse_action(policy.tokenizer, raw, policy.eos, benchmark='alfworld', legal=legal)
    expected = tuple(len(prefix) + i for i in reply['action_rows'])
    if (not parsed.valid or not parsed.rows or parsed.rows != expected or parsed.command != reply['command']
            or parsed.command == turn.command or len(raw) > 96):
        raise ValueError('Invalid teacher intervention action or action mask')
    for lane in siblings[1:]:
        lane.current = lane.game.step(parsed.command)
        lane.tokens += len(raw)
        lane.turns.append(replace(turn, raw=raw, old=[], rows=parsed.rows, command=parsed.command,
                                  following=lane.current, identifier=lane.leaf * 50 + fork,
                                  is_teacher_intervention=True))
    trunk.teacher_tokens = len(reply['raw_ids'])


def local_dynamic_self_proposer(policy):
    return local_frozen_self_proposer(policy, freeze_adapter=False)


def local_frozen_self_proposer(policy, *, freeze_adapter=True):
    """Constrained, synchronous decoding with either base or live weights."""
    import torch

    def propose_action(forest, fork, *, prompt, thought_prefix, legal_commands, excluded_command):
        trie, candidates = candidate_trie(policy.tokenizer, legal_commands, excluded_command,
                                          policy.tokenizer.eos_token_id,
                                          max_tokens=96 - len(thought_prefix))
        if candidates is None:
            return dict(no_deviation=True, command=None, raw_ids=[], action_rows=[], teacher_gen_tokens=0)
        was_training = policy.model.training
        try:
            policy.model.eval()
            with torch.inference_mode(), (policy.model.disable_adapter() if freeze_adapter else nullcontext()):
                prefix = prompt + thought_prefix

                def next_logits(generated):
                    ids = torch.tensor([prefix + generated], device=policy.weight.device, dtype=torch.long)
                    hidden = policy.base.model(input_ids=ids, use_cache=False,
                                               output_hidden_states=False, output_attentions=False).last_hidden_state[0, -1:]
                    return policy.project(hidden)[0].float().cpu().tolist()

                command, raw = constrained_greedy(next_logits, trie)
        finally:
            policy.model.train(was_training)
        parsed = parse_action(policy.tokenizer, raw, policy.eos, benchmark='alfworld', legal=candidates)
        if not parsed.valid or not parsed.rows or parsed.command != command:
            raise ValueError('Constrained local self-teacher action failed legal-action parsing')
        return dict(no_deviation=False, command=command, raw_ids=raw,
                    action_rows=list(parsed.rows), teacher_gen_tokens=len(raw))

    return SimpleNamespace(propose_action=propose_action)


def forest_input(group, arm, *, hard_gate=False):
    fork, _, leaves, tails, _ = group
    if len(leaves) != 4 or tails or not all(lane.complete for lane in leaves):
        raise ValueError('Expected a complete four-leaf forest')
    rewards = [lane.current.reward for lane in leaves]
    deviated = bool(getattr(leaves[0], 'teacher_tokens', 0))
    if arm in ('D', 'N', 'O') and (any(getattr(leaf, 'teacher_tokens', 0) for leaf in leaves)
                                   or any(t.is_teacher_intervention for leaf in leaves for t in leaf.turns)):
        raise AssertionError(f'Arm {arm} requires four blind student leaves and zero teacher action tokens')
    if arm == 'N' and any(t.has_facts or t.privileged != t.blind for leaf in leaves for t in leaf.turns):
        raise AssertionError('Arm N received privileged evidence or a non-blind prompt')
    blind, intervention, delta = branch_advantages(rewards)
    delta = delta if deviated else 0.0
    turns, credit, fork_rows = [], {}, []
    student_tokens = 0
    for i, lane in enumerate(leaves):
        for t, turn in enumerate(lane.turns):
            if i and t < fork:
                continue
            if deviated and i in (2, 3) and t == fork and intervention_rl_mask(turn) != 0:
                raise AssertionError('Missing rl_mask=0 on a teacher intervention')
            if deviated and i == 3 and t == fork:
                continue  # Shared teacher action, one draw and one set of OPD rows.
            shared = t < fork or intervention_rl_mask(turn) == 0
            advantage = rewards[i] - sum(rewards) / 4
            if deviated:
                advantage = (blind if i < 2 else intervention)[i]
            credit[id(turn)] = (0.0 if shared else advantage, 0.0)
            turns.append((turn, i, shared))
            if deviated and i in (0, 2) and t == fork:
                fork_rows.append(turn)
            if not turn.is_teacher_intervention:
                student_tokens += len(turn.raw)
    n = sum(len(t.rows) for t in fork_rows)
    gated = hard_gate and deviated and delta < 0
    gated_rows = 0
    for turn in fork_rows:
        credit[id(turn)] = (credit[id(turn)][0], max(0.0, delta) / n if n else 0.0)
        if gated and turn.is_teacher_intervention:
            credit[id(turn)] = (0.0, 0.0, 0.0)
            gated_rows += len(turn.rows)
    qualifying, rescued = conversion_counts(rewards) if (deviated or arm != 'F') else (0, 0)
    return (turns, rewards), credit, dict(fork=fork, rewards=rewards, delta=delta,
        hard_gated_zero=gated, gated_teacher_rows=gated_rows,
        no_deviation=arm == 'F' and not deviated, qualifying=qualifying, rescued=rescued,
        student_tokens=student_tokens, teacher_tokens=getattr(leaves[0], 'teacher_tokens', 0))


def training_teacher(run, policy, role, contract, legacy=False):
    from . import student
    from .ipc import Client, SUPERVISOR

    if role in (OPSD_ROLE, OPSD_F_ROLE):
        return None, student.local_frozen_self_teacher(policy)
    if role in DYNAMIC_ROLES:
        return None, student.local_dynamic_self_teacher(policy)
    if role == NOPRIV_CLIENT:
        return student.remote_teacher(run, contract, role, privileged=False, client_name=role)
    client, query = student.remote_teacher(run, contract, role, client_name='alfworld' if legacy else role)
    if legacy:
        client = Client(run / 'ipc/t.sock', contract, SUPERVISOR)
    return client, query


def rollout_options(role):
    if role == DYN_OPSD_ROOT_ROLE:
        return dict(fork_mode='root', privileged=True)
    if role in (OPSD_ROLE, OPSD_F_ROLE, *DYNAMIC_ROLES):
        return dict(privileged=True)
    return dict(privileged=False) if role == NOPRIV_CLIENT else {}


def train(run, policy, bench, panels, role, cfg, *, require_wave1_complete=True,
          target_forests=None, milestone_forests=(), checkpoint_interval_updates=None):
    import torch
    from colab import alfworld_disagreement_opd as base
    from . import student, eaf_wave1
    from .eaf_runtime import batch_tmp
    from .optimization import gated_opd

    dynamic = role in DYNAMIC_ROLES
    is_opsd = role in (OPSD_ROLE, OPSD_F_ROLE) or dynamic
    hard_gate = role == P1F_HARD_GATE_CLIENT
    is_intervention = role.startswith('F_') or role in (OPSD_F_ROLE, DYN_OPSD_F_ROLE) or hard_gate
    arm = 'F' if is_intervention else ('O' if is_opsd else role.split('_')[0])
    decision = read(run / 'lr_decision.json')
    if not is_opsd and role not in (*WAVE2_CHAIN, FORK_GRPO_CLIENT, NOPRIV_CLIENT, P1F_HARD_GATE_CLIENT):
        raise ValueError('Unknown Wave 2 client')
    if role not in WAVE2_CHAIN:
        if (cfg['seeds'][0], float(decision['selected_lr']), decision['n_match']) != (20261207, 1e-4, 128):
            raise ValueError(f'{role} seed, LR or matched budget differs from r06')
    elif require_wave1_complete:
        if not read(run / 'wave1_complete.json')['completed']:
            raise ValueError('Wave 1 completion missing')
    elif not read(run / 'wave1_paused.json')['paused']:
        raise ValueError('Wave 1 handoff missing')
    seed = cfg['seeds'][int(role[-1])]
    lr = float(decision['selected_lr'])
    target = (256 if dynamic else decision['n_match']) if target_forests is None else target_forests
    if type(target) is not int or target <= 0 or target % eaf_wave1.ROLLOUT_BATCH:
        raise ValueError('Matched budget must contain whole rollout batches')
    if dynamic:
        if not milestone_forests and target > 128:
            milestone_forests = (128,)
        if checkpoint_interval_updates is None:
            checkpoint_interval_updates = 16
    if checkpoint_interval_updates is not None and (type(checkpoint_interval_updates) is not int or
                                                     checkpoint_interval_updates <= 0):
        raise ValueError('Expected a positive checkpoint interval')
    if any(type(m) is not int or not 0 < m <= target or m % eaf_wave1.ROLLOUT_BATCH for m in milestone_forests):
        raise ValueError('Evaluation milestones must end a complete rollout batch within budget')
    milestones = sorted({*milestone_forests, target}) if dynamic or milestone_forests else []
    out = run / role
    named = [(n, p) for n, p in policy.model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in named], lr=lr, weight_decay=0)
    client, query = training_teacher(run, policy, role, cfg['contract'], legacy=require_wave1_complete and role in WAVE2_CHAIN)
    proposer = local_frozen_self_proposer(policy) if role == OPSD_F_ROLE else client
    if role == DYN_OPSD_F_ROLE:
        proposer = local_dynamic_self_proposer(policy)
    def intervene(trunk, siblings, fork):
        splice(policy, proposer, trunk, siblings, fork)
    probe = read(run / 'probe_64.json')
    def save(filename, forests):
        eaf_wave1.save_eaf_checkpoint(out / filename, policy, named, optimizer, seed,
                                      updated, forests, forests, lr, probe)
    eaf_wave1.probe_metrics(policy, probe, out, scheduled_update=0, forests=0)
    updated = tokens = qualifying = rescued = 0
    total_gated_forests = total_gated_rows = 0
    previous = None
    started = time.monotonic()
    # At most one turn of full-vocabulary targets ahead of the consumer.
    with (nullcontext() if is_opsd or arm == 'D' else ThreadPoolExecutor(max_workers=1)) as pool:
        for offset in range(0, target, 8):
            tasks = [bench.train[i % len(bench.train)] for i in range(offset, offset + 8)]
            with batch_tmp():
                groups = student.forests(run, policy, bench, tasks, offset, base.Budget(1 << 60, 1 << 60),
                    query, seed=seed, max_turns=35, intervene=intervene if is_intervention else None,
                    **rollout_options(role))
                if len(groups) != len(tasks):
                    raise ValueError('Rollout batch did not return one forest per task')
            for block_start in (0, 4):
                inputs, credit, ledger = [], {}, []
                for group in groups[block_start:block_start + 4]:
                    data, weights, row = forest_input(group, arm, hard_gate=hard_gate)
                    inputs.append(data)
                    credit.update(weights)
                    ledger.append(row)
                turns = iter(t for entries, _ in inputs for t, _, _ in entries
                             if t.rows and not gated_opd(credit[id(t)]))
                def fetch(turn):
                    # Run the IPC + H2D on the producer thread. The consumer
                    # waits on the CUDA event before using any target.
                    rows = list(query(turn, policy.temperature))
                    event = torch.cuda.Event()
                    event.record()
                    return turn, rows, event
                def next_target():
                    turn = next(turns, None)
                    return None if turn is None else pool.submit(fetch, turn)
                def prefetched(turn, temperature):
                    nonlocal pending
                    fetched, rows, event = pending.result()
                    if fetched is not turn or temperature != policy.temperature:
                        raise ValueError('Prefetched teacher target identity mismatch')
                    event.wait()
                    pending = next_target()
                    for indices, target in rows:
                        if target.is_cuda:
                            target.record_stream(torch.cuda.current_stream())
                        yield indices, target
                if arm == 'D':
                    step = student.optimize(policy, None, inputs, named, optimizer, None, credit=credit)
                    if any(step[k] != 0 for k in ('g_D', 'opd_rows', 'opd_loss', 'weight')):
                        raise AssertionError('Arm D produced an OPD gradient, row, loss or weight')
                elif is_opsd:
                    # The teacher and optimizer share the adapter and train/eval flags.
                    step = student.optimize(policy, query, inputs, named, optimizer, previous, credit=credit)
                else:
                    pending = next_target()
                    step = student.optimize(policy, prefetched, inputs, named, optimizer, previous, credit=credit)
                gated_forests = sum(r['hard_gated_zero'] for r in ledger)
                gated_rows = sum(r['gated_teacher_rows'] for r in ledger)
                if hard_gate and (step['gated_opd_rows'] != gated_rows or
                                  step['opd_rows'] + gated_rows != step['action_rows']):
                    raise AssertionError('P1F action-mask coverage mismatch')
                total_gated_forests += gated_forests
                total_gated_rows += gated_rows
                if step['g_R'] and step['g_D']:
                    previous = step['weight']
                updated += 1
                consumed = sum(r['student_tokens'] + r['teacher_tokens'] for r in ledger)
                tokens += consumed
                qualifying += sum(r['qualifying'] for r in ledger)
                rescued += sum(r['rescued'] for r in ledger)
                eaf_records.append(out / 'updates.jsonl', dict(scheduled_update=updated, forests=updated * 4,
                    delivered=step['updated'], rollout_tokens=consumed, cumulative_rollout_tokens=tokens,
                    cumulative_wall_seconds=time.monotonic() - started, forest_metrics=ledger,
                    hard_gated_forests=gated_forests, hard_gated_rows=gated_rows,
                    cumulative_hard_gated_forests=total_gated_forests, cumulative_hard_gated_rows=total_gated_rows,
                    qualifying=qualifying, rescued=rescued, conversion_rate=conversion_rate(qualifying, rescued),
                    **step))
                if updated % 4 == 0:
                    eaf_wave1.probe_metrics(policy, probe, out, scheduled_update=updated, forests=updated * 4)
                forests = updated * eaf_wave1.FORESTS_PER_UPDATE
                if forests == target or (checkpoint_interval_updates and updated % checkpoint_interval_updates == 0):
                    save('latest_checkpoint.pt', forests)
                if forests in milestones:
                    save(f'checkpoint_{forests}.pt', forests)
                if forests == target or forests in milestones:
                    eaf_wave1.evaluate(run, policy, bench, out, panels,
                                       label=f'{role}@{forests}', observed_forests=forests)
    rate = conversion_rate(qualifying, rescued) if qualifying else None
    dump(out / 'complete.json', dict(forests=target, qualifying=qualifying, rescued=rescued,
         **({'milestones': milestones} if milestones else {}),
         conversion_rate=rate, warning='low_rescue_conversion' if arm == 'F' and (rate or 0) < .25 else None))

