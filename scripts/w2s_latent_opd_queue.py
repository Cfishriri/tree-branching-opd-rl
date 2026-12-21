"""Stage 1a foreground controller, backgrounded only by the approved wake script."""
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w2s.latent_opd.launch import control


if __name__ == '__main__':
    result = control()
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(2 if result.get('status') == 'BLOCKED' else 0)
