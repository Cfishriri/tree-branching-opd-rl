"""Independent new-seed AIME 2026 evaluation of exported D0@100 on 2xA800 (sharded).

Reuses the exact w2s.latent_opd vLLM 0.11.0 stack, ActionSpace legal tokens,
prompt rendering, sampling params (temp=0.7, top_p=0.95, top_k=-1, max=31744),
and strict r09 grader, while using a fresh independent eval_seed (default 20261227)
and saving decoded text for dual-metric (r09 + official ttrl_math) verification.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import sys
import time


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", required=True, help="Installed release dir on PYTHONPATH")
    p.add_argument("--d0-run-dir", required=True, help="Run dir holding exports/D0@100 and frozen.json")
    p.add_argument("--panels-run-dir", required=True, help="Run dir holding inputs/panels.json")
    p.add_argument("--out-dir", required=True, help="Output directory under /root/data2/w2s_mvp/tmp/...")
    p.add_argument("--gpu-uuid", required=True, help="Authorized GPU UUID")
    p.add_argument("--shard-idx", type=int, choices=(0, 1), required=True)
    p.add_argument("--num-shards", type=int, default=2)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--eval-seed", type=int, default=20261227)
    p.add_argument("--block-questions", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _set_title(name: str):
    try:
        import setproctitle
        setproctitle.setproctitle(name)
        ctypes.CDLL(None).prctl(15, name.encode(), 0, 0, 0)
    except Exception:
        pass


def _resolve_and_lock_gpu(gpu_uuid: str, lock_dir: Path):
    import pynvml as nv

    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{gpu_uuid}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError(f"GPU lock busy: {lock_path}") from exc

    nv.nvmlInit()
    try:
        found = None
        for idx in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(idx)
            u = nv.nvmlDeviceGetUUID(h)
            if isinstance(u, bytes):
                u = u.decode("utf-8")
            if u == gpu_uuid:
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
                found = (idx, int(mem.used // (1024 * 1024)), len(procs))
                break
        if found is None:
            raise RuntimeError(f"GPU UUID not found: {gpu_uuid}")
    finally:
        nv.nvmlShutdown()

    idx, used_mib, n_procs = found
    if n_procs > 0 or used_mib > 2048:
        os.close(fd)
        raise RuntimeError(f"GPU {idx} ({gpu_uuid}) not idle: used={used_mib} MiB, procs={n_procs}")
    return fd, idx


def main(argv=None):
    args = _parse_args(argv)
    _set_title(f"w2s_lat_d0_aime26_s{args.shard_idx}")
    sys.path.insert(0, args.release)

    from transformers import AutoConfig, AutoTokenizer
    from w2s.latent_opd import assets, grade as grader, policy_export as pe, workers
    from w2s.latent_opd.eval_runner import publish_file, read_json
    from w2s.latent_opd.spec import MODELS, Protocol
    from w2s.latent_opd.tokens import ActionSpace, render

    d0_dir = Path(args.d0_run_dir)
    panels_dir = Path(args.panels_run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot = d0_dir / "exports" / "D0@100"
    if not (snapshot / "COMMITTED").is_file() or not (snapshot / "manifest.json").is_file():
        raise RuntimeError(f"Missing committed D0@100 export at {snapshot}")
    manifest = read_json(snapshot / "manifest.json")
    identity = manifest["identity"]
    if identity.get("arm") != "D0" or int(identity.get("step", -1)) != 100:
        raise RuntimeError(f"Unexpected export identity: {identity}")

    doc = read_json(panels_dir / "frozen.json")
    cfg = doc["runtime"]
    protocol = Protocol(**doc["protocol"])
    model_path = cfg["models"]["qwen4"]

    panels = read_json(panels_dir / "inputs" / "panels.json")
    aime26_raw = panels["aime26"]
    if isinstance(aime26_raw, dict):
        aime26_items = [dict(id=k, **v) if isinstance(v, dict) else dict(id=k, text=v) for k, v in aime26_raw.items()]
    else:
        aime26_items = list(aime26_raw)
    aime26_items.sort(key=lambda x: str(x.get("id", x.get("qid"))))
    if len(aime26_items) != 30:
        raise RuntimeError(f"Expected 30 AIME 2026 questions, got {len(aime26_items)}")

    shard_items = [q for i, q in enumerate(aime26_items) if i % args.num_shards == args.shard_idx]
    blocks = [
        shard_items[i:i + args.block_questions]
        for i in range(0, len(shard_items), args.block_questions)
    ]

    # Verify fresh seeds never collide with original 20261216 seeds
    sample_q = str(shard_items[0].get("id", shard_items[0].get("qid")))
    s_old = assets.seed("aime26", sample_q, 0, root=20261216)
    s_new = assets.seed("aime26", sample_q, 0, root=args.eval_seed)
    if s_old == s_new:
        raise RuntimeError("New eval_seed collided with original seed")

    lock_fd, gpu_idx = _resolve_and_lock_gpu(args.gpu_uuid, Path("/root/data2/w2s_mvp/locks"))
    print(f"Locked GPU {gpu_idx} ({args.gpu_uuid}) | shard {args.shard_idx}/{args.num_shards} | "
          f"{len(shard_items)} questions x {args.repeats} reps = {len(shard_items)*args.repeats} reqs | "
          f"eval_seed={args.eval_seed}", flush=True)

    meta = dict(
        arm="D0@100",
        identity=identity,
        eval_seed=args.eval_seed,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        repeats=args.repeats,
        questions=[str(q.get("id", q.get("qid"))) for q in shard_items],
        n_blocks=len(blocks),
        gpu_uuid=args.gpu_uuid,
        gpu_idx=gpu_idx,
        git_commit_sha=os.environ.get("GIT_COMMIT_SHA", ""),
    )
    publish_file(out_dir / f"shard{args.shard_idx}_meta.json", meta)

    if args.dry_run:
        os.close(lock_fd)
        print(f"DRY_RUN_OK shard={args.shard_idx} questions={len(shard_items)} blocks={len(blocks)}", flush=True)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    import vllm
    from vllm.sampling_params import RequestOutputKind

    if vllm.__version__ != "0.11.0" or os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
        raise RuntimeError("unapproved vLLM runtime or sampler env")

    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    space = ActionSpace.bind(MODELS["qwen4"], tok, embedding_rows=config.vocab_size,
                             head_rows=config.vocab_size, tied=config.tie_word_embeddings)

    cap = protocol.eval_cap
    context = 36864
    llm = vllm.LLM(
        model=model_path, dtype="bfloat16", tensor_parallel_size=1, generation_config="vllm",
        enable_prefix_caching=False, max_model_len=context, max_num_seqs=128,
        max_num_batched_tokens=4096, enable_chunked_prefill=True, trust_remote_code=False,
        gpu_memory_utilization=0.88,
    )
    pe.apply_snapshot(llm, snapshot, config, pe.Version(**identity))
    print(f"Loaded D0@100 into vLLM on GPU {gpu_idx} cleanly.", flush=True)

    def decode(ids):
        body = ids[:-1] if ids and ids[-1] == space.model.eos else ids
        return space.tokenizer.decode(body, skip_special_tokens=False)

    t0 = time.monotonic()
    total_correct = 0
    total_count = 0
    total_tokens = 0

    for bi, b_qs in enumerate(blocks):
        blk_path = out_dir / f"shard{args.shard_idx}_block{bi}.json"
        if blk_path.is_file():
            prev = read_json(blk_path)
            total_correct += sum(1 for r in prev["records"] if r["correct"])
            total_count += len(prev["records"])
            total_tokens += sum(r["tokens"] for r in prev["records"])
            print(f"[shard {args.shard_idx}] Skip existing block {bi+1}/{len(blocks)} ({len(prev['records'])} recs)", flush=True)
            continue

        rows = []
        for rep in range(args.repeats):
            for q in b_qs:
                qid = str(q.get("id", q.get("qid")))
                rows.append(dict(
                    panel="aime26",
                    qid=qid,
                    text=q["text"],
                    gold=str(q.get("gold", q.get("answer", ""))),
                    rep=rep,
                    seed=assets.seed("aime26", qid, rep, root=args.eval_seed),
                ))

        prompts = [list(render(space, r["text"], protocol=protocol).ids) for r in rows]
        if any(len(p) + cap > context for p in prompts):
            raise ValueError("generation exceeds context")

        engine, pending = llm.llm_engine, {}
        b_start = time.monotonic()
        for i, (row, ids) in enumerate(zip(rows, prompts, strict=True)):
            sampling = vllm.SamplingParams(
                temperature=0.7, top_p=0.95, top_k=-1, max_tokens=cap, seed=row["seed"],
                detokenize=False, stop_token_ids=[space.model.eos],
                allowed_token_ids=list(space.actions), output_kind=RequestOutputKind.FINAL_ONLY,
            )
            key = f"aime26:{row['qid']}:{row['rep']}"
            pending[key] = i
            engine.add_request(key, vllm.TokensPrompt(prompt_token_ids=ids), sampling)

        output = [None] * len(rows)
        while engine.has_unfinished_requests():
            for result in engine.step():
                if result.finished:
                    idx = pending.pop(result.request_id)
                    if list(result.prompt_token_ids) != prompts[idx]:
                        raise ValueError("prompt mismatch")
                    answer, = result.outputs
                    output[idx] = dict(**rows[idx], token_ids=list(answer.token_ids), finish_reason=answer.finish_reason)
        if pending:
            raise ValueError("missing request")

        workers.validate_outputs(rows, output, space, cap)
        b_elapsed = time.monotonic() - b_start

        records = []
        b_tokens = 0
        b_corr = 0
        b_trunc = 0
        for item in output:
            text_out = decode(item["token_ids"])
            trunc = item["finish_reason"] != "stop"
            g = grader.grade(text_out, item["gold"], contest="aime", protocol=protocol,
                             model=space.model, truncated=trunc)
            n_tok = len(item["token_ids"])
            b_tokens += n_tok
            b_corr += int(g.strict_score)
            b_trunc += int(trunc)
            records.append(dict(
                panel="aime26",
                qid=item["qid"],
                rep=item["rep"],
                seed=item["seed"],
                gold=item["gold"],
                tokens=n_tok,
                finish_reason=item["finish_reason"],
                truncated=trunc,
                correct=bool(g.strict_score),
                format_error=bool(g.format_error),
                reason=g.reason,
                answers=list(g.answers),
                text=text_out,
            ))

        publish_file(blk_path, dict(
            shard_idx=args.shard_idx, block_idx=bi, elapsed_s=b_elapsed,
            tokens=b_tokens, tok_per_s=b_tokens / max(b_elapsed, 1e-6),
            correct=b_corr, n=len(records), truncated=b_trunc, records=records,
        ))
        total_correct += b_corr
        total_count += len(records)
        total_tokens += b_tokens
        print(f"[shard {args.shard_idx}] Block {bi+1}/{len(blocks)} DONE in {b_elapsed:.1f}s "
              f"({b_tokens/max(b_elapsed,1e-6):.1f} tok/s) | blk={b_corr}/{len(records)} "
              f"({100*b_corr/len(records):.2f}%, trunc={b_trunc}) | cum={total_correct}/{total_count} "
              f"({100*total_correct/total_count:.2f}%)", flush=True)

    wall = time.monotonic() - t0
    summary = dict(
        status="complete",
        shard_idx=args.shard_idx,
        eval_seed=args.eval_seed,
        correct=total_correct,
        n=total_count,
        acc_pct=100.0 * total_correct / max(total_count, 1),
        tokens=total_tokens,
        wall_s=wall,
    )
    publish_file(out_dir / f"shard{args.shard_idx}_summary.json", summary)
    print(f"[shard {args.shard_idx}] COMPLETE {total_correct}/{total_count} ({summary['acc_pct']:.2f}%) in {wall:.1f}s", flush=True)
    os.close(lock_fd)


if __name__ == "__main__":
    main()
