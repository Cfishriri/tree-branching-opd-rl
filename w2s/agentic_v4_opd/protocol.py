"""Frozen V4 hyperparameters and hash-verified, complete official data pools."""
from dataclasses import asdict, dataclass
from collections import Counter
import hashlib
import json
from pathlib import Path

from w2s.agentic.data_manifest import TASK_TYPES, _identity, digest as file_sha

PROTOCOL_VERSION = "agentic_v4_lg_treeopd_20261201"
PROTOCOL_REVISION = "fullresp-stepmean-lam012"
STAGE1_ARMS = ("B0", "M2", "M1", "B2", "B1", "B0m")
ALL_ARMS = STAGE1_ARMS + ("C1",)
OPD_ARMS = ("B2", "M1", "M2", "C1")
SPLITS = ("train", "valid_seen", "valid_unseen")
OFFICIAL_COUNTS = dict(train=3553, valid_seen=140, valid_unseen=134)
COMPARISONS = (("B1", "B0m"), ("B2", "B0m"), ("M1", "B2"), ("M2", "M1"))


@dataclass(frozen=True)
class Config:
    protocol_revision: str = PROTOCOL_REVISION
    L: int = 50
    max_new_tokens: int = 96
    temperature: float = 0.8
    group_size: int = 4
    c_max_tree: int = 24000
    c_max_b0: int = 19200
    max_student_prompt_tokens: int = 7840
    max_summary_tokens: int = 256
    max_teacher_seq_tokens: int = 8192
    opd_lambda: float = 0.012
    clip_eps: float = 0.2
    gate_clip: float = 2.0
    rl_denom: int = 19200
    opd_step_denom: int = 50
    update_batch_tokens: int = 32768
    stage0_budget_tokens: int = 262144
    stage1_arm_budget_tokens: int = 262144
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple = ("q_proj", "v_proj")
    lr: float = 1e-5
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ref_kl_beta: float = 0.0
    seed: int = 20261201
    data_seed: int = 20261201
    eval_greedy: bool = True

    def __post_init__(self):
        for name in ("lora_targets", "adam_betas"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        # Production configuration is frozen, not a hyperparameter search surface.
        for field in self.__dataclass_fields__.values():
            if getattr(self, field.name) != field.default:
                raise ValueError("V4 frozen configuration mismatch: " + field.name)

    def to_dict(self):
        return asdict(self)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def keyed_seed(*parts):
    return int(digest(parts)[:15], 16)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _validate_pools(pools):
    seen_paths, seen_hashes, seen_ids = set(), set(), set()
    for split in SPLITS:
        rows = pools[split]
        if not rows or {r["task_type"] for r in rows} != set(TASK_TYPES):
            raise ValueError("All six task types required: " + split)
        for row in rows:
            path = str(Path(row["game_file"]).resolve())
            if row["partition"] != split or row["task_type"] not in TASK_TYPES:
                raise ValueError("Task partition/type mismatch")
            if path in seen_paths or row["game_sha256"] in seen_hashes or row["task_id"] in seen_ids:
                raise ValueError("Duplicate or cross-split file/content identity")
            seen_paths.add(path)
            seen_hashes.add(row["game_sha256"])
            seen_ids.add(row["task_id"])


def build_manifest(data_root, output_dir, *, require_official_counts=True):
    root, output = Path(data_root).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Manifest destination already exists")
    pools = {}
    for split in SPLITS:
        split_root = root / "json_2.1.1" / split
        rows = []
        for path in sorted(split_root.rglob("game.tw-pddl")):
            task, scene, trial = _identity(path, split_root)
            rows.append(dict(task_id=split + "/" + trial, task_type=task, scene_group=scene,
                game_file=str(path.resolve()), game_sha256=file_sha(path), partition=split))
        pools[split] = rows
    _validate_pools(pools)
    if require_official_counts and {k: len(v) for k, v in pools.items()} != OFFICIAL_COUNTS:
        raise ValueError("Official full-pool counts mismatch")
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(protocol=PROTOCOL_VERSION, data_root=str(root), partitions={})
    for split, rows in pools.items():
        path = output / (split + ".jsonl")
        path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["partitions"][split] = dict(file=path.name, tasks_sha256=file_sha(path), count=len(rows),
            task_types=dict(sorted(Counter(r["task_type"] for r in rows).items())),
            scene_groups=dict(sorted(Counter(r["scene_group"] for r in rows).items())))
    atomic_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(path, *, require_official_counts=True, verify_game_hashes=True):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["protocol"] != PROTOCOL_VERSION or set(manifest["partitions"]) != set(SPLITS):
        raise ValueError("Manifest protocol/splits mismatch")
    pools = {}
    for split in SPLITS:
        entry = manifest["partitions"][split]
        tasks = (path.parent / entry["file"]).resolve()
        if tasks.parent != path.parent or file_sha(tasks) != entry["tasks_sha256"]:
            raise ValueError("Task list path/hash mismatch")
        rows = [json.loads(s) for s in tasks.read_text(encoding="utf-8").splitlines() if s.strip()]
        if len(rows) != entry["count"] or dict(Counter(r["task_type"] for r in rows)) != entry["task_types"] or dict(Counter(r["scene_group"] for r in rows)) != entry["scene_groups"]:
            raise ValueError("Manifest statistics mismatch")
        if verify_game_hashes:
            for row in rows:
                if file_sha(row["game_file"]) != row["game_sha256"]:
                    raise ValueError("Game content hash mismatch")
        pools[split] = rows
    _validate_pools(pools)
    if require_official_counts and {k: len(v) for k, v in pools.items()} != OFFICIAL_COUNTS:
        raise ValueError("Official full-pool counts mismatch")
    return pools


def train_stream(rows, data_seed=20261201):
    epoch = 0
    while True:
        ordered = sorted(rows, key=lambda r: (digest((data_seed, epoch, r["task_id"])), r["task_id"]))
        for row in ordered:
            yield epoch, row
        epoch += 1


def stage0_subset(rows, data_seed=20261201):
    result = []
    for task in TASK_TYPES:
        candidates = sorted((r for r in rows if r["task_type"] == task),
            key=lambda r: (digest((data_seed, "stage0", r["task_id"])), r["task_id"]))
        if len(candidates) < 2:
            raise ValueError("Stage 0 stratum underfilled: " + task)
        result.extend(candidates[:2])
    return result
