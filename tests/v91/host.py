"""CPU-only integration fixture. No model downloads or local inference configs."""
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / 'build/v0.9.1/test-host'
SPECIAL = {'<|im_start|>': 248045, '<|im_end|>': 248046, '<think>': 248068, '</think>': 248069}


def build():
    BIN.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run([os.getenv('CXX', 'g++'), '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-Icsrc/server', '-isystem', 'csrc/common', 'tests/v91/host.cpp',
                    'csrc/server/server.cpp', *sorted((ROOT / 'csrc/server/http').glob('*.cpp')),
                    'csrc/server/embeddings.cpp', '-pthread', '-lpcre2-8',
                    '-lz', '-ldl', '-o', str(BIN)], check=True, cwd=ROOT)


def tokenizer(path):
    extra = iter(range(256, 512))
    vocab = {chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(extra)): i for i in range(256)}
    path.write_text(json.dumps({
        'model': {'vocab': vocab, 'merges': []},
        'added_tokens': [{'content': text, 'id': token} for text, token in SPECIAL.items()],
        'pre_tokenizer': {'pretokenizers': [{'pattern': {'Regex': '(?s).+'}}]},
    }))


class Worker:
    def __init__(self, depth=2):
        self.depth = depth

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='paradox-host-')
        root = Path(self.tmp.name)
        tok = root / 'tokenizer.json'
        tokenizer(tok)
        self.proc = subprocess.Popen([str(BIN), '--serve', '--model', 'stub', '--tokenizer', str(tok),
                                      '--ctx-size', '65536', '--max-queue-depth', str(self.depth)],
                                     cwd=root, env={'PARADOX_RUNTIME_DIR': str(root)}, stdin=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        try:
            self.port = json.loads(self.proc.stderr.readline())['port']
            for _ in range(500):
                if self.proc.poll() is not None:
                    break
                try:
                    if self.request('/health')[0] == 200:
                        return self
                except OSError:
                    pass
                time.sleep(.01)
            raise RuntimeError('stub worker failed to initialize')
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        self.proc.terminate()
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.tmp.cleanup()
        with self.proc.stderr as errors:
            if self.proc.returncode:
                raise RuntimeError(errors.read().decode())

    def reply(self, text):
        ids = []
        for part in re.split('(' + '|'.join(map(re.escape, SPECIAL)) + ')', text):
            ids.extend([SPECIAL[part]] if part in SPECIAL else part.encode())
        self.proc.stdin.write((' '.join(map(str, ids)) + '\n').encode())
        self.proc.stdin.flush()

    def prompt(self):
        raw = (Path(self.tmp.name) / 'prompt').read_text()
        names = {i: text.encode() for text, i in SPECIAL.items()}
        return b''.join(names[i] if i in names else bytes([i]) for i in map(int, raw.split())).decode()

    def send(self, path, data=None, headers=None, method=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        body = data if data is None or isinstance(data, bytes) else json.dumps(data).encode()
        conn.request(method or ('GET' if data is None else 'POST'), path, body, headers or {})
        return conn

    @staticmethod
    def receive(conn):
        try:
            with conn.getresponse() as response:
                data = response.read().decode()
                return response.status, (data if response.headers.get_content_type() == 'text/event-stream'
                                         else json.loads(data))
        finally:
            conn.close()

    def request(self, path, data=None, headers=None, method=None):
        return self.receive(self.send(path, data, headers, method))
