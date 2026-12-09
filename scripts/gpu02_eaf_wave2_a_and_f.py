"""CPU preflight for the Wave 2 programs executed by the r05 unified supervisor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gpu02_eaf_wave1_smoke_and_e import main


if __name__ == '__main__':
    if '--dry-run' not in sys.argv:
        raise SystemExit('Launch the full queue with scripts/wake_eaf_r05.sh')
    main()

