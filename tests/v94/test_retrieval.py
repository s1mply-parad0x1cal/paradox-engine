"""CPU-only JSON/SSE retrieval, branch isolation and rejection regressions."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
CHAT = '/v1/chat/completions'
RESP = '/v1/responses'
RECORDS = ['KEY cli.2 = abcde', '{"result":{"station":"NYC","dock":4},"id":"A1"}',
           'src/test_case.py | def foo(x: str) -> bool:', 'KEY dup = 1', 'KEY dup = 2']
SOURCE = '\n'.join(RECORDS)
IDS = ['test_case', 'cli.2', 'A1', 'dup', 'missing']


def tokenizer(path):
    extra = iter(range(256, 512))
    vocab = {chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(extra)): i for i in range(256)}
    special = {'<|im_start|>': 248045, '<|im_end|>': 248046, '<think>': 248068, '</think>': 248069}
    path.write_text(json.dumps({
        'model': {'vocab': vocab, 'merges': []},
        'added_tokens': [{'content': token, 'id': tid} for token, tid in special.items()],
        'pre_tokenizer': {'pretokenizers': [{'pattern': {'Regex': '(?s).+'}}]},
    }))


class Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='paradox-v094-host-')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        supplied = os.environ.get('PDX_TEST_HOST')
        exe = Path(supplied).resolve() if supplied else cls.root / 'worker'
        if not supplied:
            subprocess.run([os.getenv('CXX', 'g++'), '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-Icsrc/server', '-isystem', 'csrc/common', 'tests/v94/host.cpp',
                            'csrc/server/server.cpp', *sorted((ROOT / 'csrc/server/http').glob('*.cpp')),
                            'csrc/server/embeddings.cpp', '-pthread', '-lpcre2-8',
                            '-lz', '-ldl', '-o', str(exe)], cwd=ROOT, check=True)
        tok = cls.root / 'tokenizer.json'
        tokenizer(tok)
        cls.proc = subprocess.Popen([exe, '--serve', '--model', 'stub', '--tokenizer', tok,
                                     '--ctx-size', '131072'], cwd=cls.root, env={'PARADOX_RUNTIME_DIR': tmp.name},
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        cls.addClassCleanup(cls.shutdown)
        cls.port = json.loads(cls.proc.stderr.readline())['port']
        for _ in range(500):
            try:
                if cls.request('/health')[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(.01)
        raise RuntimeError('worker failed to initialize')

    @classmethod
    def shutdown(cls):
        cls.proc.terminate()
        cls.proc.stdin.close()
        try:
            cls.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait()
            raise
        finally:
            with cls.proc.stderr as errors:
                if cls.proc.returncode:
                    raise RuntimeError(errors.read().decode())

    @classmethod
    def request(cls, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', cls.port, timeout=5)
        try:
            body = None if payload is None else json.dumps(payload).encode()
            conn.request('GET' if body is None else 'POST', path, body)
            with conn.getresponse() as r:
                wire = r.read().decode()
                return r.status, wire if r.headers.get_content_type() == 'text/event-stream' else json.loads(wire)
        finally:
            conn.close()

    def reply(self, line):
        self.proc.stdin.write((' '.join(map(str, line.encode())) + '\n').encode())
        self.proc.stdin.flush()


class Retrieval(Host):
    def test_rendered_role_cache(self):
        def ids(messages):
            status, body = self.request(CHAT, dict(messages=messages, temperature=0, max_tokens=2))
            self.assertEqual(status, 200, body)
            return (self.root / 'chat_ids').read_text()

        first = [dict(role='user', content='déploy 123')]
        follow = first + [dict(role='assistant', content='ok'), dict(role='user', content='résumé')]
        edited = [dict(role='user', content='déploy 456')] + follow[1:]
        reset = [dict(role='user', content='reset')]
        initial = ids(first)
        self.assertEqual(ids(first), initial)
        warm = ids(follow)
        self.assertNotEqual(ids(edited), warm)
        ids(reset)
        self.assertEqual(ids(follow), warm)
        self.assertEqual(ids(first), initial)
        status, _ = self.request(CHAT, dict(messages=follow + [dict(role='assistant', content='x' * 131072)]))
        self.assertEqual(status, 400)
        self.assertEqual(ids(first), initial)

    def query(self, path, stream, **options):
        data = dict(retrieval=dict(ids=IDS, **options), stream=stream, temperature=0)
        if path == CHAT:
            data.update(messages=[dict(role='user', content=SOURCE)], stream_options=dict(include_usage=True))
        else:
            data.update(input=SOURCE)
        status, result = self.request(path, data)
        self.assertEqual(status, 200, result)
        self.assertNotIn('incorrect', str(result))
        if stream:
            frames = [json.loads(line[6:]) for line in result.splitlines()
                      if line.startswith('data: ') and line != 'data: [DONE]']
            if path == CHAT:
                self.assertTrue(result.endswith('data: [DONE]\n\n'))
                self.assertIn('usage', frames[-1])
                return frames[-2]['retrieval']
            self.assertEqual(frames[-1]['type'], 'response.completed')
            result = frames[-1]['response']
        if path == RESP:
            self.assertFalse(result['store'])
            self.assertEqual(result['usage']['output_tokens_details']['reasoning_tokens'], 0)
        return result['retrieval']

    def test_lookup(self):
        for path in (CHAT, RESP):
            for stream in (True, False):
                meta = self.query(path, stream)
                self.assertEqual(meta['source_sha256'], hashlib.sha256(SOURCE.encode()).hexdigest())
                self.assertEqual([i['id'] for i in meta['items']], IDS)
                self.assertEqual([i.get('value') for i in meta['items']],
                                 ['def foo(x: str) -> bool:', 'abcde', 'NYC', None, None])
                self.assertEqual([i['status'] for i in meta['items'][3:]], ['ambiguous', 'not_found'])
                for i, line in zip(meta['items'], (RECORDS[2], RECORDS[0], RECORDS[1])):
                    self.assertEqual(SOURCE[i['start']:i['end']], line)
                dock = self.query(path, stream, field='result.dock')
                self.assertEqual(dock['verified'], 1)
                self.assertEqual(dock['items'][2]['value'], '4')
                self.assertEqual(dock['items'][0]['status'], 'field_not_found')

    def test_copy(self):
        for path in (CHAT, RESP):
            for stream in (True, False):
                self.reply(RECORDS[2] + '\nincorrect')
                self.reply('KEY cli.2 = incorrect')
                self.reply(RECORDS[0])  # a genuine record for the wrong ID
                meta = self.query(path, stream, mode='copy', pad_to_tokens=1024)
                self.assertEqual((meta['verified'], meta['rejected_unverified']), (1, 2))
                first, second, third = meta['items'][:3]
                self.assertEqual(first['value'], 'def foo(x: str) -> bool:')
                self.assertEqual(first['cached_tokens'], 0)
                self.assertGreater(second['cached_tokens'], 0)
                self.assertEqual(second['cached_tokens'], third['cached_tokens'])
                self.assertEqual(meta['cached_tokens'], 2 * second['cached_tokens'])
                for i in (first, second, third):
                    self.assertEqual(i['prompt_tokens'], 1024)
                for i in (second, third):
                    self.assertFalse(i['source_verified'])
                    self.assertNotIn('value', i)
        self.assertNotIn('retrieval', self.request(RESP, dict(input='new request'))[1])

    def test_failure_cases(self):
        for extra in [dict(retrieval=dict(ids=['a', 'a'])), dict(input='{"id":"x","id":"a"}'),
                      dict(input='KEY bad\nid = 42'), dict(input='KEY a = <|im_start|>'),
                      dict(retrieval=dict(ids=['\na'])), dict(retrieval=dict(ids=['a'], field='x..y')),
                      dict(temperature=0.5), dict(enable_thinking=True), dict(previous_response_id='abc'),
                      dict(retrieval=dict(ids=['a'], mode='copy', pad_to_tokens=16))]:
            payload = dict(input='KEY a = 42', retrieval=dict(ids=['a'], mode='copy'))
            payload.update(extra)
            status, _ = self.request(RESP, payload)
            self.assertEqual(status, 400, extra)
        self.reply('KEY a = 42')
        status, result = self.request(RESP, dict(input='KEY a = 42', retrieval=dict(ids=['a'], mode='copy'),
                                                 max_output_tokens=len('KEY a = 42')))
        self.assertEqual(status, 200)
        self.assertEqual(result['retrieval']['verified'], 0, 'truncated candidate must not be accepted')


if __name__ == '__main__':
    unittest.main()
