PROTOCOL = 'docs/MUSIQUE_V2_DEDAG_LAZY_MISS_PROTOCOL_20261205.md'
V2_PROTOCOL_SHA = 'c7f95461e1a0b9fa6a8c99f4fe266a7330f159a4010741a4a32e612919e5a7c4'
PROTOCOL_SHA = V2_PROTOCOL_SHA
MODEL = '/public/huggingface-models/Qwen/Qwen3-8B'
INDEX_SHA = '99be5dcf6ab1d8a5bf2efa64d367481334065321bb6976c47d1309c52ccbeda9'
SEED = 20261204
BLOCKS, QUESTIONS_PER_BLOCK = 32, 8
SLOTS = [dict(slot_id=arm, arm=arm, train_seed=SEED) for arm in ('G1_PR', 'G3_A', 'G3_B', 'G3_C')]
HOLDER_PIDS = (54949, 55020, 55086, 55169)
RECEIPT = 'runs/agentic_v4_opd_20261130/musique_v2_dedag_launch_receipt_20261205.json'
PAIRS = (('G3_B', 'G1_PR'), ('G3_A', 'G1_PR'), ('G3_C', 'G1_PR'), ('G3_B', 'G3_A'), ('G3_C', 'G3_B'))
