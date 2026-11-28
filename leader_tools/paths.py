"""Repository-relative resources shared by all leader tools."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = ROOT / 'configs/local/leader_arm'
DEFAULT_MAPPING = LOCAL / 'left_mapping_draft.json'
RUNS = ROOT / 'runs/leader_arm'


def ensure_local_mapping():
    """Bootstrap an explicitly uncalibrated example; never overwrite local calibration."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in ('left_reference_example.json', 'left_mapping_draft.json'):
        target = LOCAL / name
        if not target.exists():
            try:
                with target.open('x') as stream:
                    stream.write((HERE / 'examples' / name).read_text())
            except FileExistsError:
                pass


def require_captured_reference(config):
    if config.get('reference_status') == 'needs_capture':
        raise ValueError('Capture your leader reference first: bash scripts/leader.sh preview --live --reset')
