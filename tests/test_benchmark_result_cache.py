import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import benchmark_result_cache as cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git('init', '-q')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'user.name', 'Test')
        self.base = self.commit('src/a.py', 'a = 1\n')
        self.store = self.root / 'store'
        self.report = self.root / 'report.json'
        self.report.write_text('{"status":"complete"}')
        self.ident = cache.identity(self.root, self.base, 'pilot', {'model': 'sha256:a'})

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.root), *args]).decode().strip()

    def commit(self, path, data):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        self.git('add', path)
        self.git('commit', '-qm', path)
        return self.git('rev-parse', 'HEAD')

    def record(self):
        return cache.record(self.store, self.ident, self.base, '42', [self.report])

    def test_operational_docs_only(self):
        head = self.commit('docs/actions-cost-control.md', 'new policy')
        self.assertEqual(cache.plan(self.root, self.base, head)['decision'], 'lookup_prior_evidence')
        self.assertEqual(cache.fingerprint(self.root, head), self.ident['fingerprint'])

    def test_source_and_unknown_invalidate(self):
        for name in ('src/a.py', 'docs/unknown.md', '.github/workflows/new.yml'):
            head = self.commit(name, 'changed')
            self.assertEqual(cache.plan(self.root, self.base, head)['decision'], 'run_or_review')
            self.assertNotEqual(cache.fingerprint(self.root, head), self.ident['fingerprint'])

    def test_missing_ref_conservative(self):
        self.assertEqual(cache.plan(self.root, '0' * 40, self.base)['decision'], 'run_or_review')

    def test_hit_is_not_acceptance_and_context_change_misses(self):
        self.record()
        hit = cache.lookup(self.store, self.ident)
        self.assertEqual(hit['status'], 'hit')
        self.assertFalse(hit['acceptance_granted'])
        other = cache.identity(self.root, self.base, 'pilot', {'model': 'sha256:b'})
        self.assertEqual(cache.lookup(self.store, other)['status'], 'miss')

    def test_tamper_and_extra_file(self):
        dest = Path(self.record()['path'])
        (dest / 'extra').write_text('untrusted')
        self.assertEqual(cache.lookup(self.store, self.ident)['status'], 'miss')
        (dest / 'extra').unlink()
        (dest / 'report.json').write_text('modified')
        self.assertEqual(cache.lookup(self.store, self.ident)['status'], 'miss')

    def test_expiry(self):
        dest = Path(self.record()['path'])
        manifest = json.loads((dest / 'manifest.json').read_bytes())
        with patch.object(cache.time, 'time', return_value=manifest['created_epoch'] + 15 * 86400):
            self.assertEqual(cache.lookup(self.store, self.ident)['status'], 'miss')

    def test_immutable(self):
        self.record()
        with self.assertRaises(ValueError):
            self.record()

    def test_symlink_report(self):
        self.report.unlink()
        self.report.symlink_to(self.root / 'src/a.py')
        with self.assertRaises(ValueError):
            self.record()


if __name__ == '__main__':
    unittest.main()
