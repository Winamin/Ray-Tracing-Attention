"""Local model selection, user data locations and feature switches."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = Path(os.environ.get('RT_HOME', str(ROOT / '.local'))).expanduser().resolve()

# Canonical feature switches and their earlier names, if any.
_ALIASES = {
    'RT_MANTISSA': ('RT_MANTISSA_BACKEND', 'shader'),
    'RT_SHADER_FP16': ('RT_FP16', '0'),
    'RT_FP16': (None, '0'),
    'RT_OPTIMIZE': ('RT_RESIDENT_OPTIMIZED', '1'),
    'RT_QUERY_STATS': ('RT_FUNCTION_QUERY_STATS', '0'),
}


def environment(name, default=None):
    """Read a feature switch, falling back to its earlier name."""
    value = os.environ.get(name)
    alias, fallback = _ALIASES.get(name, (None, default))
    if value is None and alias is not None:
        value = os.environ.get(alias)
    return fallback if value is None else value


def flag(name):
    value = environment(name)
    if value not in ('0', '1'):
        raise ValueError(f'{name} must be 0 or 1')
    return value == '1'


def mantissa_backend():
    value = environment('RT_MANTISSA')
    if value not in ('rt', 'shader'):
        raise ValueError('RT_MANTISSA must be rt or shader')
    return value


def configure_environment(*, mantissa=None, shader_fp16=None, optimize=None, query_stats=None):
    """Apply command-line switches to this process and its worker."""
    if mantissa is not None:
        os.environ['RT_MANTISSA'] = mantissa
    if shader_fp16 is not None:
        os.environ['RT_SHADER_FP16'] = '1' if shader_fp16 else '0'
    if optimize is not None:
        os.environ['RT_OPTIMIZE'] = '1' if optimize else '0'
    if query_stats is not None:
        os.environ['RT_QUERY_STATS'] = '1' if query_stats else '0'


def default_model():
    if os.environ.get('RT_MODEL'):
        return Path(os.environ['RT_MODEL']).expanduser().resolve()
    selection = LOCAL / 'active_model.json'
    if selection.exists():
        return Path(json.loads(selection.read_text(encoding='utf8'))['directory'])
    return LOCAL / 'models/default'


def select_model(directory):
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / 'active_model.json').write_text(
        json.dumps({'directory': str(Path(directory).resolve())}, indent=2), encoding='utf8')
