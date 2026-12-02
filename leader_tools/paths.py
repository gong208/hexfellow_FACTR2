"""Repository-relative resources shared by all leader tools."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = ROOT / 'configs/local/leader_arm'
DEFAULT_MAPPINGS = {side: LOCAL / f'{side}_mapping_draft.json' for side in ('left', 'right')}
DEFAULT_MAPPING = DEFAULT_MAPPINGS['left']
RUNS = ROOT / 'runs/leader_arm'


def ensure_local_mapping(side='left'):
    """Bootstrap an explicitly uncalibrated example; never overwrite local calibration."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in (f'{side}_reference_example.json', f'{side}_mapping_draft.json'):
        target = LOCAL / name
        if not target.exists():
            try:
                with target.open('x') as stream:
                    stream.write((HERE / 'examples' / name).read_text())
            except FileExistsError:
                pass


def require_captured_reference(config):
    if config.get('reference_status') == 'needs_capture':
        side = config.get('side', 'left')
        raise ValueError(f'Capture your {side} leader reference first: '
                         f'bash scripts/leader.sh preview --side {side} --live --reset')
