import io
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
import zipfile

from scripts import selective_benchmark as s


class SelectiveTests(unittest.TestCase):
    def test_pairs_and_budget(self):
        p = s.select(s.RAG, ['scripts/benchmark_mixed_read_write.py'], 'auto', 120)
        self.assertEqual(p['scheduled'], ['sustained'])
        self.assertEqual(len(p['matrix']['include']), 2)
        self.assertEqual({x['transport'] for x in p['matrix']['include']}, {'default', 'no_keepalive'})
        self.assertEqual(s.select(s.RAG, None, 'auto', 239)['decision'], 'deferred_budget')
        self.assertEqual(s.select(s.RAG, None, 'auto', 239)['matrix']['include'], [])

    def test_shared_and_unknown(self):
        for changed in (None, ['scripts/benchmark_retrieval_load.py'], ['src/core/vector_store.py'], ['unknown.md']):
            self.assertEqual(s.select(s.RAG, changed, 'auto', 240)['scheduled'], ['retrieval', 'sustained'])

    def test_docs_and_atomic_r03(self):
        self.assertEqual(s.select(s.RAG, list(s.DOCS), 'auto', 0)['decision'], 'no_input_change')
        self.assertEqual(s.select(s.TAI, ['scripts/a.py'], 'auto', 329)['scheduled'], [])
        self.assertEqual(s.select(s.TAI, None, 'full', 330)['scheduled'], ['r03'])
        self.assertFalse(s.select(s.TAI, None, 'full', 330)['acceptance_granted'])

    def test_git_change_and_missing_ref(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def git(*args):
                return subprocess.check_output(['git', '-C', d, *args]).decode().strip()
            git('init', '-q')
            git('config', 'user.email', 'fixture@example.invalid')
            git('config', 'user.name', 'fixture')
            (root / 'file').write_text('a')
            git('add', '.')
            git('commit', '-qm', 'base')
            base = git('rev-parse', 'HEAD')
            (root / 'file').rename(root / 'other')
            git('add', '-A')
            git('commit', '-qm', 'rename')
            head = git('rev-parse', 'HEAD')
            self.assertEqual(s.changes(root, base, head), ['file', 'other'])
            self.assertIsNone(s.changes(root, head, base))
            self.assertIsNone(s.changes(root, '0'*40, head))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.spec = s.specs(s.TAI)[0]
        self.sha = 'a'*40
        self.fp = 'b'*64
        self.now = int(time.time())
        self.run = {'id': 42, 'status': 'completed', 'conclusion': 'success', 'run_attempt': 1,
                    'event': 'push', 'repository': {'id': s.REPOS[s.TAI]},
                    'head_repository': {'id': s.REPOS[s.TAI]}, 'actor': {'login': 'Taitv01'},
                    'triggering_actor': {'login': 'Taitv01'}, 'path': '.github/workflows/'+self.spec[3],
                    'head_sha': self.sha}
        self.ident = {'schema': 1, 'benchmark': self.spec[1], 'fingerprint': self.fp,
                      'context': {'variant': self.spec[2]}, 'purpose': 'historical_evidence_only'}
        self.key = s.digest(s.canonical(self.ident))
        self.report = b'{"status":"complete"}'
        self.manifest = {'identity': self.ident, 'key': self.key, 'source_commit': self.sha,
                         'source_run_id': '42', 'created_epoch': self.now,
                         'reports': {'report.json': s.digest(self.report)}, 'acceptance_granted': False}

    def archive(self, extra=None, report=None):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.writestr(self.key+'/manifest.json', json.dumps(self.manifest))
            z.writestr(self.key+'/report.json', self.report if report is None else report)
            if extra:
                z.writestr(extra, b'bad')
        data = buf.getvalue()
        a = {'id': 7, 'name': self.spec[0], 'expired': False, 'digest': 'sha256:'+s.digest(data),
             'size_in_bytes': len(data), 'workflow_run': {'id': 42}}
        return data, a

    def verify(self, data, a):
        return s.verify_archive(data, a, self.run, self.spec, self.fp, self.fp, self.now)

    def test_valid_is_historical_only(self):
        hit = self.verify(*self.archive())
        self.assertEqual(hit['status'], 'historical_hit')
        self.assertFalse(hit['acceptance_granted'])
        self.assertFalse(hit['current_environment_verified'])

    def test_digest_tamper(self):
        data, a = self.archive()
        a['digest'] = 'sha256:'+'0'*64
        with self.assertRaises(ValueError):
            self.verify(data, a)
        with self.assertRaises(ValueError):
            self.verify(*self.archive(report=b'{}'))

    def test_expiry_and_provenance(self):
        self.manifest['created_epoch'] -= 15*86400
        with self.assertRaises(ValueError):
            self.verify(*self.archive())
        self.manifest['created_epoch'] = self.now
        self.manifest['source_run_id'] = '43'
        with self.assertRaises(ValueError):
            self.verify(*self.archive())

    def test_archive_traversal(self):
        with self.assertRaises(ValueError):
            self.verify(*self.archive(extra='../bad'))

    def test_trusted_run_rejects_pr_failure_rerun(self):
        self.assertTrue(s.trusted_run(self.run, s.TAI, 42, self.spec[3]))
        for key, value in [('event','pull_request'), ('conclusion','failure'), ('run_attempt',2),
                           ('actor',{'login':'stranger'}), ('head_repository',{'id':0})]:
            self.assertFalse(s.trusted_run(dict(self.run, **{key:value}), s.TAI, 42, self.spec[3]))

    def test_discovery_mock(self):
        from unittest.mock import patch
        data, a = self.archive()
        run = self.run
        class API:
            def api(self, path):
                return {'artifacts':[a]} if '?' in path else run
            def archive(self, artifact_id):
                return data
        with patch.object(s, 'fingerprint', return_value=self.fp):
            hit = s.discover(API(), Path('.'), s.TAI, self.sha, self.spec)
            self.assertEqual(hit['status'], 'historical_hit')
            run['event'] = 'pull_request'
            self.assertEqual(s.discover(API(), Path('.'), s.TAI, self.sha, self.spec)['status'], 'miss_or_unavailable')


if __name__ == '__main__':
    unittest.main()
