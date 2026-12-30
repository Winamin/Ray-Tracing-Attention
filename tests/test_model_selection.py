"""Dynamic model selection and build-cache cleanup; no GPU or native worker needed."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ray_tracing.compiler import build as build_module
from ray_tracing.runtime import settings

WORKER = 'rt_optical_resident.exe' if os.name == 'nt' else 'rt_optical_resident'


def make_export(directory, *, mtime=None):
    directory.mkdir(parents=True, exist_ok=True)
    asset = directory / settings.MODEL_ASSET
    asset.write_bytes(b'asset')
    if mtime is not None:
        os.utime(asset, (mtime, mtime))
    return directory.resolve()


def make_directory_link(link, target):
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        if os.name != 'nt':
            return False
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, OSError, AttributeError):
        return False


class ModelSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('RT_MODEL', None)
        root = Path(self.tmp.name).resolve()
        self.repo = root / 'repo'
        self.repo.mkdir()
        self.local = self.repo / '.local'
        self.local.mkdir()
        root_patch = mock.patch.object(settings, 'ROOT', self.repo)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def write_selection(self, record):
        (self.local / 'active_model.json').write_text(json.dumps(record), encoding='utf8')

    def test_rt_model_overrides_activation_and_discovery(self):
        activated = make_export(self.local / 'models' / 'activated')
        settings.select_model(activated, local=self.local)
        override = make_export(Path(self.tmp.name) / 'override')
        with mock.patch.dict(os.environ, {'RT_MODEL': str(override)}):
            self.assertEqual(settings.default_model(local=self.local), override)

    def test_select_model_records_path_relative_to_rt_home(self):
        directory = make_export(self.local / 'models' / 'a')
        settings.select_model(directory, local=self.local)
        recorded = json.loads((self.local / 'active_model.json').read_text(encoding='utf8'))
        self.assertEqual(recorded, {'directory': 'models/a', 'root': 'home'})
        self.assertEqual(settings.default_model(local=self.local), directory)

    def test_selected_path_survives_moving_rt_home(self):
        directory = make_export(self.local / 'models' / 'a')
        settings.select_model(directory, local=self.local)
        moved = Path(self.tmp.name) / 'moved'
        self.local.rename(moved)
        self.assertEqual(settings.default_model(local=moved), (moved / 'models' / 'a').resolve())

    def test_repository_relative_selection_is_not_shadowed_by_rt_home(self):
        directory = make_export(self.repo / 'exports' / 'model')
        make_export(self.repo / '.local' / 'models' / 'model')
        settings.select_model(directory, local=self.local)
        recorded = json.loads((self.local / 'active_model.json').read_text(encoding='utf8'))
        self.assertEqual(recorded, {'directory': 'exports/model', 'root': 'repo'})
        self.assertEqual(settings.default_model(local=self.local), directory)

    def test_selection_outside_known_roots_stays_absolute(self):
        directory = make_export(Path(self.tmp.name) / 'elsewhere' / 'model')
        settings.select_model(directory, local=self.local)
        recorded = json.loads((self.local / 'active_model.json').read_text(encoding='utf8'))
        self.assertTrue(Path(recorded['directory']).is_absolute())
        self.assertNotIn('root', recorded)
        self.assertEqual(settings.default_model(local=self.local), directory)

    def test_legacy_absolute_and_relative_records_resolve(self):
        older = make_export(self.local / 'models' / 'older', mtime=1_700_000_000)
        make_export(self.local / 'models' / 'newer', mtime=1_800_000_000)
        for record in ({'directory': str(older)}, {'directory': 'models/older'}):
            with self.subTest(record=record):
                self.write_selection(record)
                self.assertEqual(settings.default_model(local=self.local), older)

    def test_stale_activation_falls_back_to_newest_export(self):
        make_export(self.local / 'models' / 'old', mtime=1_700_000_000)
        newest = make_export(self.local / 'models' / 'new', mtime=1_800_000_000)
        self.write_selection({'directory': 'models/QwenFlash'})
        self.assertEqual(settings.default_model(local=self.local), newest)

    def test_activation_without_export_asset_falls_back_to_discovery(self):
        newest = make_export(self.local / 'models' / 'new')
        (self.local / 'models' / 'source').mkdir()
        (self.local / 'models' / 'source' / 'model.json').write_text('{}', encoding='utf8')
        for record in ({'directory': 'models/source'}, {'directory': str(self.local / 'models' / 'source')},
                       {'directory': 'models/new', 'root': 'home'}):
            with self.subTest(record=record):
                self.write_selection(record)
                self.assertEqual(settings.default_model(local=self.local), newest)

    def test_unreadable_activation_falls_back_to_discovery(self):
        newest = make_export(self.local / 'models' / 'model')
        for content in ('not json', '[]', '{"directory": 5}', '{}', '{"other": "models/model"}',
                        '{"directory": "models/a\\u0000b"}', '{"directory": "models/model", "root": 7}'):
            with self.subTest(content=content):
                (self.local / 'active_model.json').write_text(content, encoding='utf8')
                self.assertEqual(settings.default_model(local=self.local), newest)

    def test_directories_without_asset_are_not_models(self):
        (self.local / 'models' / 'source').mkdir(parents=True)
        (self.local / 'models' / 'source' / 'model.json').write_text('{}', encoding='utf8')
        (self.local / 'models' / 'readme.txt').write_text('', encoding='utf8')
        self.assertEqual(settings.default_model(local=self.local), self.local / 'models' / 'default')
        self.assertEqual(settings.available_models(local=self.local), [])

    def test_available_models_orders_newest_first(self):
        old = make_export(self.local / 'models' / 'old', mtime=1_700_000_000)
        new = make_export(self.local / 'models' / 'new', mtime=1_800_000_000)
        (self.local / 'models' / 'build').mkdir()
        self.assertEqual(settings.available_models(local=self.local), [new, old])

    def test_cli_resolves_default_asset_at_parser_time(self):
        from ray_tracing.runtime import cli
        old = make_export(self.local / 'models' / 'old', mtime=1_700_000_000)
        newest = make_export(self.local / 'models' / 'new', mtime=1_800_000_000)
        self.write_selection({'directory': 'models/QwenFlash'})
        with mock.patch.object(settings, 'LOCAL', self.local):
            self.assertEqual(cli.parser().parse_args([]).asset, newest / settings.MODEL_ASSET)
            settings.select_model(old, local=self.local)
            self.assertEqual(cli.parser().parse_args([]).asset, old / settings.MODEL_ASSET)

    def test_cli_missing_asset_lists_available_models(self):
        from ray_tracing.runtime import cli
        make_export(self.local / 'models' / 'qwen35')
        make_export(self.local / 'models' / 'qwenpaw', mtime=1_800_000_000)
        output = io.StringIO()
        with mock.patch.object(settings, 'LOCAL', self.local), mock.patch.object(cli, 'LOCAL', self.local), \
                contextlib.redirect_stdout(output):
            code = cli.main(['--asset', str(self.local / 'missing.bin'), '--no-log', '--json'])
        self.assertEqual(code, 1)
        message = json.loads(output.getvalue())['message']
        self.assertIn('RT 资产不存在', message)
        self.assertIn('qwen35', message)
        self.assertIn('qwenpaw', message)


class CacheCleanup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.cache = self.root / 'build'
        self.shader_cache = self.cache / 'shader-cache'
        self.shader_cache.mkdir(parents=True)

    def build_dir(self, name, mtime, shaders=(), key='a' * 64):
        directory = self.cache / name
        directory.mkdir()
        (directory / 'complete').write_text(key, encoding='utf8')
        os.utime(directory / 'complete', (mtime, mtime))
        (directory / WORKER).write_bytes(b'worker')
        for shader in shaders:
            (directory / shader).write_bytes(shader.encode())
            (self.shader_cache / shader).write_bytes(shader.encode())
        return directory

    def test_keeps_newest_complete_builds_and_their_shaders(self):
        old = self.build_dir('old', 100, ['a.spv'])
        new = self.build_dir('new', 200, ['b.spv'])
        unused = self.shader_cache / 'unused.spv'
        unused.write_bytes(b'zzz')
        summary = build_module.clean_cache(1, cache=self.cache)
        self.assertEqual(summary, {'builds_removed': 1, 'builds_kept': 1, 'shaders_removed': 2,
                                   'shaders_kept': 1, 'skipped': 0})
        self.assertFalse(old.exists())
        self.assertTrue(new.is_dir())
        self.assertFalse((self.shader_cache / 'a.spv').exists())
        self.assertTrue((self.shader_cache / 'b.spv').is_file())
        self.assertFalse(unused.exists())

    def test_zero_keep_clears_builds_and_shaders(self):
        self.build_dir('a', 100, ['a.spv'])
        summary = build_module.clean_cache(cache=self.cache)
        self.assertEqual(summary, {'builds_removed': 1, 'builds_kept': 0, 'shaders_removed': 1,
                                   'shaders_kept': 0, 'skipped': 0})
        self.assertEqual(list(self.cache.iterdir()), [self.shader_cache])

    def test_incomplete_legacy_and_stray_entries_removed_even_when_kept(self):
        partial = self.cache / 'partial'
        partial.mkdir()
        (partial / 'rt_model_config.h').write_text('', encoding='utf8')
        legacy = self.build_dir('legacy', 300, ['legacy.spv'], key='0123456789abcdef')
        missing_worker = self.build_dir('missing-worker', 400, ['missing.spv'])
        (missing_worker / WORKER).unlink()
        (self.cache / 'stray.txt').write_text('', encoding='utf8')
        complete = self.build_dir('ok', 100, ['ok.spv'])
        summary = build_module.clean_cache(5, cache=self.cache)
        self.assertEqual(summary['builds_removed'], 4)
        self.assertEqual(summary['builds_kept'], 1)
        self.assertEqual(summary['shaders_removed'], 2)
        self.assertEqual(summary['shaders_kept'], 1)
        self.assertFalse(partial.exists())
        self.assertFalse(legacy.exists())
        self.assertFalse(missing_worker.exists())
        self.assertTrue(complete.is_dir())

    def test_missing_cache_is_harmless(self):
        summary = build_module.clean_cache(cache=self.root / 'absent')
        self.assertEqual(summary, {'builds_removed': 0, 'builds_kept': 0, 'shaders_removed': 0,
                                   'shaders_kept': 0, 'skipped': 0})

    def test_negative_keep_rejected(self):
        with self.assertRaises(ValueError):
            build_module.clean_cache(-1, cache=self.cache)

    def test_linked_shader_cache_is_not_followed(self):
        external = self.root / 'external-shaders'
        external.mkdir()
        (external / 'precious.spv').write_bytes(b'precious')
        self.shader_cache.rmdir()
        if not make_directory_link(self.shader_cache, external):
            self.skipTest('cannot create a directory link on this platform')
        summary = build_module.clean_cache(cache=self.cache)
        self.assertTrue((external / 'precious.spv').is_file())
        self.assertEqual((summary['shaders_removed'], summary['shaders_kept'], summary['skipped']), (0, 0, 1))

    def test_locked_entry_is_skipped_and_its_shaders_survive(self):
        locked = self.build_dir('locked', 100, ['locked.spv'])
        other = self.build_dir('other', 200, ['other.spv'])
        real_rmtree = build_module.shutil.rmtree

        def rmtree(path, *args, **kwargs):
            if Path(path).name == 'locked':
                raise PermissionError('in use')
            return real_rmtree(path, *args, **kwargs)

        with mock.patch.object(build_module.shutil, 'rmtree', rmtree):
            summary = build_module.clean_cache(0, cache=self.cache)
        self.assertEqual(summary, {'builds_removed': 1, 'builds_kept': 0, 'shaders_removed': 1,
                                   'shaders_kept': 1, 'skipped': 1})
        self.assertTrue(locked.is_dir())
        self.assertFalse(other.exists())
        self.assertTrue((self.shader_cache / 'locked.spv').is_file())
        self.assertFalse((self.shader_cache / 'other.spv').exists())

    def test_clean_command_uses_rt_home_cache(self):
        self.build_dir('old', 100, ['a.spv'])
        kept = self.build_dir('new', 200, ['b.spv'])
        with mock.patch.object(build_module, 'LOCAL', self.root), contextlib.redirect_stdout(io.StringIO()) as out:
            build_module.main(['--clean', '--keep', '1'])
        result = json.loads(out.getvalue())
        self.assertEqual(result['cache'], str(self.cache))
        self.assertEqual((result['builds_kept'], result['builds_removed'], result['skipped']), (1, 1, 0))
        self.assertTrue(kept.is_dir())

    def test_clean_rejects_model_or_keep_without_clean(self):
        with mock.patch.object(build_module, 'LOCAL', self.root), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_module.main(['--clean', 'some-model'])
            with self.assertRaises(SystemExit):
                build_module.main(['some-model', '--keep', '1'])
            with self.assertRaises(SystemExit):
                build_module.main(['--clean', '--keep', '-1'])


if __name__ == '__main__':
    unittest.main()
