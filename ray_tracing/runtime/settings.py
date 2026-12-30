"""Local model selection, user data locations and feature switches."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = Path(os.environ.get('RT_HOME', str(ROOT / '.local'))).expanduser().resolve()

# Canonical feature switches and their earlier names, if any.
_ALIASES = {
    'RT_MANTISSA': ('RT_MANTISSA_BACKEND', 'shader'),
    'RT_FUSION': (None, 'off'),
    'RT_OPS': (None, 'none'),
    'RT_TREE': (None, 'direct'),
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


FUSION_MODES = ('off', 'ray', 'hybrid')
RT_TREE_MODES = ('direct', 'cached', 'geometric')
BACKENDS = ('standard', 'rt_function', 'shader_tensor')


RT_OPERATORS = ('embedding', 'norm', 'rope', 'qk', 'pv', 'state', 'argmax')


def rt_operators(value=None):
    """Canonical order keeps equivalent selections on the same worker build."""
    value = environment('RT_OPS') if value is None else value
    if value == 'none':
        return ()
    if value == 'all':
        return RT_OPERATORS
    names = value.split(',')
    if not set(names).issubset(RT_OPERATORS) or len(set(names)) != len(names):
        raise ValueError('RT_OPS expects none, all or a comma-separated subset of ' + ','.join(RT_OPERATORS))
    return tuple(name for name in RT_OPERATORS if name in names)


def add_rt_operators(parser):
    def operator_list(value):
        try:
            rt_operators(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        return value

    parser.add_argument('--rt-ops', type=operator_list, default=None, metavar='LIST',
                        help='Optional rt_function ray operators: none, all or a comma-separated subset of '
                             + ','.join(RT_OPERATORS))


def fusion_mode():
    value = environment('RT_FUSION')
    if value not in FUSION_MODES:
        raise ValueError('RT_FUSION must be off, ray or hybrid')
    return value


def configure_environment(*, mantissa=None, rt_fusion=None, rt_tree=None, rt_ops=None, shader_fp16=None, optimize=None, query_stats=None):
    """Apply command-line switches to this process and its worker."""
    if rt_ops is not None:
        rt_operators(rt_ops)
        os.environ['RT_OPS'] = rt_ops
    if mantissa is not None:
        os.environ['RT_MANTISSA'] = mantissa
    if rt_fusion is not None:
        os.environ['RT_FUSION'] = rt_fusion
    if rt_tree is not None:
        os.environ['RT_TREE'] = rt_tree
    if shader_fp16 is not None:
        os.environ['RT_SHADER_FP16'] = '1' if shader_fp16 else '0'
    if optimize is not None:
        os.environ['RT_OPTIMIZE'] = '1' if optimize else '0'
    if query_stats is not None:
        os.environ['RT_QUERY_STATS'] = '1' if query_stats else '0'


MODEL_ASSET = 'optical_model.bin'


def _is_export(directory):
    return directory.is_dir() and (directory / MODEL_ASSET).is_file()


def _model_roots(local):
    return {'home': local, 'repo': Path(ROOT).resolve()}


def _recorded_directory(recorded, root, local):
    """Resolve an active_model.json entry to an export directory, or None when stale.

    Records written by select_model() carry the root ('home' for RT_HOME, 'repo' for the
    repository) that anchored the relative path. Legacy records without it try RT_HOME first.
    """
    try:
        path = Path(recorded).expanduser()
        roots = _model_roots(local)
        base = roots.get(root) if isinstance(root, str) else None
        if path.is_absolute():
            candidates = [path]
        elif base is not None:
            candidates = [base / path]
        else:
            candidates = [roots['home'] / path, roots['repo'] / path]
        for candidate in candidates:
            if _is_export(candidate):
                return candidate.resolve()
    except (OSError, ValueError):
        return None
    return None


def _portable_directory(directory, local):
    """Store directories under RT_HOME or the repository with the root that anchors them."""
    for root, base in _model_roots(local).items():
        try:
            return directory.relative_to(base).as_posix(), root
        except ValueError:
            continue
    return str(directory), None


def available_models(local=None):
    """Exported model directories under RT_HOME/models, most recently exported first."""
    local = LOCAL if local is None else Path(local).expanduser().resolve()
    models = local / 'models'
    try:
        entries = list(models.iterdir()) if models.is_dir() else []
    except OSError:
        return []
    exports = [path for path in entries if _is_export(path)]

    def recency(path):
        try:
            return ((path / MODEL_ASSET).stat().st_mtime, path.name)
        except OSError:
            return (0.0, path.name)

    return sorted(exports, key=recency, reverse=True)


def default_model(local=None):
    """Resolve the model directory at call time.

    RT_MODEL wins. Otherwise the entry recorded by rt-compile --activate is used while it
    still points at an export directory; a stale or unreadable entry falls back to the
    newest export under RT_HOME/models instead of pinning one model name.
    """
    local = LOCAL if local is None else Path(local).expanduser().resolve()
    if os.environ.get('RT_MODEL'):
        return Path(os.environ['RT_MODEL']).expanduser().resolve()
    selection = local / 'active_model.json'
    if selection.is_file():
        try:
            record = json.loads(selection.read_text(encoding='utf8'))
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict):
            recorded, root = record.get('directory'), record.get('root')
            if isinstance(recorded, str) and recorded:
                candidate = _recorded_directory(recorded, root, local)
                if candidate is not None:
                    return candidate
    exports = available_models(local)
    return exports[0] if exports else local / 'models/default'


def select_model(directory, local=None):
    """Record the active model portably so the selection survives moving RT_HOME or the checkout."""
    local = LOCAL if local is None else Path(local).expanduser().resolve()
    directory = Path(directory).expanduser().resolve()
    local.mkdir(parents=True, exist_ok=True)
    portable, root = _portable_directory(directory, local)
    record = {'directory': portable}
    if root is not None:
        record['root'] = root
    (local / 'active_model.json').write_text(json.dumps(record, indent=2), encoding='utf8')
