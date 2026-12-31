"""CPU-only loopback coverage of HTTP dispatch, streaming and worker handoff."""
import http.client
import json
import time
import unittest

if __package__:
    from .test_retrieval import CHAT, RESP, Host
else:
    from test_retrieval import CHAT, RESP, Host


def chat(text):
    return dict(messages=[dict(role='user', content=text)], enable_thinking=False)


class ServerRoutes(Host):
    def send(self, path, data=None, *, method='POST', client='http'):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        self.addCleanup(conn.close)
        body = json.dumps(data).encode() if isinstance(data, dict) else data
        conn.request(method, path, body, {'X-Paradox-Client': client})
        return conn

    @staticmethod
    def receive(conn):
        with conn.getresponse() as response:
            return response.status, json.loads(response.read())

    def test_chat_json_and_stream(self):
        data = chat('short answer')
        status, result = self.request(CHAT, data)
        self.assertEqual(status, 200, result)
        self.assertEqual(result['object'], 'chat.completion')
        choice, = result['choices']
        self.assertEqual(choice['message']['content'], 'ok')
        self.assertEqual(choice['finish_reason'], 'stop')

        status, wire = self.request(CHAT, dict(data, stream=True, stream_options=dict(include_usage=True)))
        self.assertEqual(status, 200, wire)
        frames = wire.split('\n\n')
        self.assertEqual(frames[-2:], ['data: [DONE]', ''])
        chunks = [json.loads(frame.removeprefix('data: ')) for frame in frames[:-2]]
        self.assertEqual({c['object'] for c in chunks}, {'chat.completion.chunk'})
        self.assertEqual(len({c['id'] for c in chunks}), 1)
        self.assertEqual(chunks[-1]['choices'], [])
        cold = result['usage']
        self.assertEqual(cold['prompt_tokens_details']['cached_tokens'], 0)
        warm = dict(cold, prompt_tokens_details=dict(cached_tokens=cold['prompt_tokens']))
        self.assertEqual(chunks[-1]['usage'], warm)
        self.assertEqual(self.request(CHAT, data)[1]['usage'], warm)
        edited = self.request(CHAT, chat('edited input'))[1]
        self.assertEqual(edited['usage']['prompt_tokens_details']['cached_tokens'], 0)
        parts = [c['choices'][0] for c in chunks[:-1]]
        self.assertEqual(parts[0]['delta']['role'], 'assistant')
        self.assertEqual(''.join(p['delta'].get('content', '') for p in parts), 'ok')
        self.assertEqual(parts[-1]['finish_reason'], 'stop')

    def test_responses_stream_history_and_delete(self):
        data = dict(input='first question', reasoning=dict(effort='none'), store=True)
        status, wire = self.request(RESP, dict(data, stream=True))
        self.assertEqual(status, 200, wire)
        events = []
        for frame in wire.removesuffix('\n\n').split('\n\n'):
            name, body = frame.splitlines()
            event = json.loads(body.removeprefix('data: '))
            self.assertEqual(name, 'event: ' + event['type'])
            self.assertEqual(event['sequence_number'], len(events))
            events.append(event)
        self.assertEqual(events[0]['type'], 'response.created')
        self.assertEqual(events[-1]['type'], 'response.completed')
        saved = events[-1]['response']
        self.assertEqual(saved['id'], events[0]['response']['id'])
        self.assertEqual(saved['output'][0]['content'][0]['text'], 'ok')
        self.assertEqual(''.join(e['delta'] for e in events if e['type'] == 'response.output_text.delta'), 'ok')

        follow = dict(data, input='follow up', previous_response_id=saved['id'], store=False, max_output_tokens=1)
        status, reply = self.request(RESP, follow)
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply['previous_response_id'], saved['id'])
        self.assertEqual(reply['status'], 'incomplete')
        self.assertEqual(reply['incomplete_details']['reason'], 'max_output_tokens')
        self.assertEqual(reply['output'][0]['content'][0]['text'], 'o')
        self.assertEqual(reply['usage']['output_tokens'], 1)
        # Decode the mock's byte tokens without the special turn delimiters.
        ids = map(int, (self.root / 'chat_ids').read_text().split())
        prompt = bytes(i for i in ids if i < 256)
        self.assertLess(prompt.index(b'first question'), prompt.index(b'ok'))
        self.assertLess(prompt.index(b'ok'), prompt.index(b'follow up'))
        self.assertEqual(self.receive(self.send(RESP + '/' + reply['id'], method='DELETE'))[0], 404)

        path = RESP + '/' + saved['id']
        self.assertEqual(self.receive(self.send(path, method='DELETE')),
                         (200, dict(object='response.deleted', deleted=True, id=saved['id'])))
        status, error = self.request(RESP, follow)
        self.assertEqual((status, error['error']['code']), (400, 'previous_response_not_found'))

    def test_route_errors_and_recovery(self):
        self.assertEqual(self.request(RESP), (404, {'error': 'unknown endpoint'}))
        for path, method, body in [(RESP + '/', 'DELETE', None), (RESP + '/bad', 'DELETE', {}),
                                   (CHAT, 'POST', b'{'), (RESP, 'POST', dict(input='hi', model='missing'))]:
            with self.subTest(path=path, method=method):
                status, error = self.receive(self.send(path, body, method=method))
                self.assertEqual((status, error['error']['type']), (400, 'invalid_request_error'))
        self.assertEqual(self.request(CHAT, chat('after errors'))[0], 200)

    def wait_state(self, **fields):
        deadline = time.monotonic() + 5
        while True:
            status, state = self.request('/v1/paradox/state')
            self.assertEqual(status, 200)
            if fields.items() <= state.items():
                return state
            if time.monotonic() >= deadline:
                self.fail((fields, state))
            time.sleep(.01)

    def test_queued_disconnect_and_active_abort(self):
        # begin_copy waits for stdin. Keep the worker occupied while HTTP
        # accepts a second client, prunes its socket and aborts the active turn.
        data = dict(input='KEY a = 42', retrieval=dict(ids=['a'], mode='copy'))
        active = self.send(RESP, data, client='pdxh')
        try:
            self.wait_state(busy=True, client_tag='pdxh', wire_surface='responses')
            dropped = self.send(CHAT, chat('dropped'))
            self.wait_state(queued_requests=1)
            next_turn = self.send(CHAT, chat('survivor'))
            self.wait_state(queued_requests=2)
            dropped.close()
            self.wait_state(queued_requests=1)
            self.assertEqual(self.request('/v1/paradox/abort', {}), (200, dict(aborted=True, was_busy=True)))
        finally:
            self.reply('KEY a = 42')
        status, error = self.receive(active)
        self.assertEqual((status, error['error']['message']), (400, 'request interrupted'))
        status, result = self.receive(next_turn)
        self.assertEqual(status, 200, result)
        self.assertEqual(result['choices'][0]['message']['content'], 'ok')
        turns = self.wait_state(busy=False, queued_requests=0)['turns'][-2:]
        self.assertEqual([(t['wire_surface'], t['aborted']) for t in turns],
                         [('responses', True), ('chat_completions', False)])
        self.assertEqual(turns[-1]['user_preview'], 'survivor')


if __name__ == '__main__':
    unittest.main()
