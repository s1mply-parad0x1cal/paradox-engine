"""Queue integration against real HTTP and tap state with deterministic CPU replies."""
import json
import time
import unittest
from host import Worker, build

CHAT = '/v1/chat/completions'
DETACHED = '/v1/paradox/turns'
STATE = '/v1/paradox/state'
RESPONSES = '/v1/responses'


def chat(text):
    return dict(model='stub', messages=[dict(role='user', content=text)], enable_thinking=False)


def wait_for(worker, **fields):
    for _ in range(250):
        status, data = worker.request(STATE)
        if status == 200 and fields.items() <= data.items():
            return data
        time.sleep(.01)
    raise AssertionError((fields, data))


class FifoTests(unittest.TestCase):
    def test_fifo_cancel_detached_and_full(self):
        with Worker(depth=2) as w:
            model = w.request('/v1/models')[1]['data'][0]
            state = w.request(STATE)[1]
            for item in [model, state]:
                self.assertEqual(item['context_length'], 65536)
                self.assertEqual(item['max_model_len'], 65536)
                self.assertEqual(item['capabilities'], dict(tools=True, reasoning=True, vision=False, audio=False))
            active = w.send(CHAT, chat('first'), {'x-PARADOX-client': 'PI', 'User-Agent': 'codex-cli/1.0'})
            wait_for(w, busy=True, queued_requests=0, client_tag='pi')
            cancelled = w.send(CHAT, chat('cancelled'))
            wait_for(w, queued_requests=1)
            status, ack = w.request(DETACHED, chat('detached'), {'User-Agent': 'aider/1.0 private-label'})
            self.assertEqual(status, 202)
            wait_for(w, queued_requests=2)
            for endpoint in [CHAT, RESPONSES, DETACHED]:
                status, error = w.request(endpoint, chat('rejected'))
                self.assertEqual(status, 429)
                self.assertEqual(error['error']['code'], 'queue_full')
            cancelled.close()
            wait_for(w, queued_requests=1)
            last = w.send(CHAT, chat('last'), {'User-Agent': 'openai-python/1.0 hermes-agent/2.0 private-label',
                                              'Authorization': 'Bearer private-label'})
            wait_for(w, queued_requests=2)
            w.reply('one')
            status, result = w.receive(active)
            self.assertEqual(status, 200)
            self.assertEqual(result['choices'][0]['message']['content'], 'one')
            wait_for(w, active_turn_id=ack['turn_id'], busy=True, queued_requests=1)
            self.assertIn('first', w.prompt())
            w.reply('two')
            wait_for(w, busy=True, client_tag='hermes', queued_requests=0)
            self.assertIn('detached', w.prompt())
            w.reply('three')
            status, result = w.receive(last)
            self.assertEqual(status, 200)
            self.assertEqual(result['choices'][0]['message']['content'], 'three')
            self.assertIn('last', w.prompt())
            state = wait_for(w, busy=False)
            self.assertNotIn('private-label', json.dumps(state))
            self.assertEqual([x['client_tag'] for x in state['turns']], ['pi', 'aider', 'hermes'])
            self.assertEqual([x['wire_surface'] for x in state['turns']], ['chat_completions'] * 3)
            self.assertEqual([x['detached'] for x in state['turns']], [False, True, False])
            self.assertGreater(state['turns'][1]['start_seq'], state['turns'][0]['end_seq'])
            self.assertGreater(state['cached_tokens'], 0)

    def test_no_waiting_slots(self):
        with Worker(depth=0) as w:
            active = w.send(CHAT, chat('first'))
            wait_for(w, busy=True)
            self.assertEqual(w.request(CHAT, chat('full'))[0], 429)
            w.reply('done')
            self.assertEqual(w.receive(active)[0], 200)
            wait_for(w, busy=False)
            status, error = w.request(CHAT, b'{"messages":')
            self.assertEqual(status, 400)
            self.assertEqual(error['error']['type'], 'invalid_request_error')
            w.reply('ok')
            self.assertEqual(w.request(CHAT, chat('after error'))[0], 200)

    def test_responses_delete_is_serialized(self):
        with Worker(depth=2) as w:
            req = dict(model='stub', input='question', store=True)
            w.reply('first')
            status, saved = w.request(RESPONSES, req, {'X-Paradox-Client': 'codex'})
            self.assertEqual(status, 200)
            active = w.send(CHAT, chat('active'))
            wait_for(w, busy=True, client_tag='http')
            delete = w.send(RESPONSES + '/' + saved['id'], method='DELETE')
            wait_for(w, queued_requests=1)
            follow = w.send(RESPONSES, dict(req, previous_response_id=saved['id']))
            wait_for(w, queued_requests=2)
            w.reply('unblock')
            self.assertEqual(w.receive(active)[0], 200)
            self.assertEqual(w.receive(delete)[0], 200)
            status, result = w.receive(follow)
            self.assertEqual(status, 400)
            self.assertEqual(result['error']['code'], 'previous_response_not_found')
            state = wait_for(w, busy=False, queued_requests=0)
            self.assertEqual(state['turns'][0]['wire_surface'], 'responses')
            self.assertEqual(state['turns'][0]['client_tag'], 'codex')

    def test_abort_does_not_cancel_next_turn(self):
        with Worker(depth=1) as w:
            status, ack = w.request(DETACHED, chat('abort'))
            self.assertEqual(status, 202)
            wait_for(w, busy=True, active_turn_id=ack['turn_id'])
            second = w.send(CHAT, chat('after abort'), {'X-Paradox-Client': 'private-label'})
            wait_for(w, queued_requests=1)
            self.assertTrue(w.request('/v1/paradox/abort', {})[1]['was_busy'])
            w.reply('discard')
            wait_for(w, busy=True, active_turn_id=ack['turn_id'] + 1)
            w.reply('safe')
            status, result = w.receive(second)
            self.assertEqual(status, 200)
            self.assertEqual(result['choices'][0]['message']['content'], 'safe')
            state = wait_for(w, busy=False)
            self.assertEqual([r['aborted'] for r in state['turns']], [True, False])
            self.assertEqual(state['client_tag'], 'http')
            self.assertNotIn('private-label', json.dumps(state))


if __name__ == '__main__':
    build()
    unittest.main(verbosity=2)
