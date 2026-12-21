"""Exercise the actual loopback wire protocol with a deterministic token source."""
import json
import unittest

from host import Worker, build

RESP = '/v1/responses'
CHAT = '/v1/chat/completions'
SCHEMA = dict(type='object', additionalProperties=False, required=['path'],
              properties=dict(path=dict(type='string', enum=['abc'], default='abc'),
                              depth=dict(minimum=1, maximum=4, anyOf=[dict(type='integer')],
                                         oneOf=[dict(type='number')])))
READ = dict(type='function', name='read', description='Read file', parameters=SCHEMA, strict=True)
CALL = '<tool_call>\n<function=read>\n<parameter=path>abc</parameter>\n</function>\n</tool_call>'


class Responses(unittest.TestCase):
    def setUp(self):
        worker = Worker()
        self.w = worker.__enter__()
        self.addCleanup(worker.__exit__)

    def turn(self, prompt='hi', reply='ok', **options):
        self.w.reply(reply)
        data = dict(input=prompt, model='stub', reasoning={'effort': 'none'})
        data.update(options)
        status, result = self.w.request(RESP, data, {'X-Paradox-Client': 'codex'})
        self.assertEqual(status, 200, result)
        if not data.get('stream'):
            return result
        events = []
        for frame in result.removesuffix('\n\n').split('\n\n'):
            event, body = frame.splitlines()
            item = json.loads(body.removeprefix('data: '))
            self.assertEqual(event, 'event: ' + item['type'])
            self.assertEqual(item['sequence_number'], len(events))
            events.append(item)
        self.names = [e['type'].removeprefix('response.') for e in events]
        self.assertEqual(self.names[:2], ['created', 'in_progress'])
        terminal = events[-1]['response']
        self.assertEqual(terminal['status'], self.names[-1])
        self.assertEqual(terminal['id'], events[0]['response']['id'])
        self.assertEqual(terminal['output'], [e['item'] for e in events if e['type']=='response.output_item.done'])
        self.assertEqual(list(range(len(terminal['output']))),
                         [e['output_index'] for e in events if e['type']=='response.output_item.added'])
        return terminal

    def missing(self, rid):
        code, data = self.w.request(RESP, dict(input='missing', previous_response_id=rid))
        self.assertEqual(code, 400)
        self.assertEqual(data['error']['code'], 'previous_response_not_found')

    def test_sse_channels_and_usage(self):
        result = self.turn(reply='x</think>ß', reasoning=dict(effort='medium'), stream=True)
        self.assertEqual(self.names[2:], [
            'output_item.added', 'reasoning_summary_part.added', 'reasoning_summary_text.delta',
            'reasoning_summary_text.done', 'reasoning_summary_part.done', 'output_item.done',
            'output_item.added', 'content_part.added', 'output_text.delta', 'output_text.done',
            'content_part.done', 'output_item.done', 'completed'])
        self.assertEqual(result['output'][0]['summary'][0]['text'], 'x')
        self.assertEqual(result['output'][1]['content'][0]['text'], 'ß')
        self.assertEqual(result['usage']['output_tokens_details']['reasoning_tokens'], 1)
        self.assertEqual(result['usage']['output_tokens'], 5)
        state = self.w.request('/v1/paradox/state')[1]
        self.assertEqual((state['client_tag'], state['wire_surface']), ('codex', 'responses'))

    def test_codex_exec_interactive_placeholder(self):
        ns = dict(type='namespace', name='message_user', tools=[dict(type='function', name='request_user_input')])
        data = self.turn([dict(role='developer', content=[dict(type='input_text', text=t)])
                          for t in ['first', 'second']] + [dict(role='user', content='hello')],
                         tools=[ns, READ], store=False, stream=True)
        self.assertEqual([t['name'] for t in data['tools']], ['read'])
        self.assertIn('first', self.w.prompt())
        self.assertIn('second', self.w.prompt())
        ns['tools'].append(READ)
        self.assertEqual(self.w.request(RESP, dict(input='hi', tools=[ns]))[0], 400)

    def test_tool_chain_and_stateless_replay(self):
        first = self.turn(reply=CALL, tools=[READ], stream=True)
        self.assertEqual(self.names[2:], ['output_item.added', 'function_call_arguments.delta',
                                         'function_call_arguments.done', 'output_item.done', 'completed'])
        call = first['output'][0]
        self.assertEqual(json.loads(call['arguments']), dict(path='abc'))
        result = dict(type='function_call_output', call_id=call['call_id'],
                      output=[dict(type='input_text', text='a'), dict(type='text', text='b')])
        follow = self.turn([result], previous_response_id=first['id'], tools=[READ])
        self.assertGreater(follow['usage']['input_tokens_details']['cached_tokens'], 0)
        prompt = self.w.prompt()
        self.assertIn('ab', prompt)
        for word in ('minimum', 'maximum', 'anyOf', 'oneOf', 'default', 'enum', 'required', 'additionalProperties'):
            self.assertIn(word, prompt)
        replay = self.turn([dict(role='user', content=[dict(type='input_text', text='hi')]), call, result],
                           tools=[dict(type='function', function={k:v for k,v in READ.items() if k!='type'})],
                           store=False)
        self.assertEqual(prompt, self.w.prompt())
        self.missing(replay['id'])

    def test_incomplete_and_replaced_instructions(self):
        result = self.turn(reply='long', stream=True, max_output_tokens=2, instructions='original')
        self.assertEqual(self.names[-1], 'incomplete')
        self.assertEqual(result['incomplete_details']['reason'], 'max_output_tokens')
        self.assertEqual(result['output'][0]['content'][0]['text'], 'lo')
        self.turn('again', instructions='replacement', previous_response_id=result['id'],
                  text={'format': {'type': 'json_schema', 'schema': SCHEMA, 'name': 'file'}})
        self.assertNotIn('original', self.w.prompt())
        self.assertIn('replacement', self.w.prompt())
        self.assertIn('additionalProperties', self.w.prompt())

    def test_abort_and_terminal_receipt(self):
        from test_fifo import wait_for
        conn = self.w.send(RESP, dict(model='stub', input='long', stream=True))
        wait_for(self.w, busy=True)
        self.assertTrue(self.w.request('/v1/paradox/abort', {})[1]['was_busy'])
        self.w.reply('never printed')
        status, raw = self.w.receive(conn)
        self.assertEqual(status, 200)
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: ')]
        self.assertEqual([e['type'] for e in events],
                         ['response.created', 'response.in_progress', 'response.failed'])
        self.assertEqual(events[-1]['response']['status'], 'failed')
        self.assertFalse(events[-1]['response']['store'])
        self.assertEqual([t['aborted'] for t in wait_for(self.w, busy=False)['turns']], [True])
        self.assertEqual(self.turn()['status'], 'completed')

    def test_history_expiry(self):
        ids = [self.turn(str(n))['id'] for n in range(17)]
        self.assertEqual(len(set(ids)), len(ids))
        self.missing(ids[0])
        resp = self.turn('next', previous_response_id=ids[1])
        status, deleted = self.w.request(RESP+'/'+resp['id'], method='DELETE')
        self.assertEqual(status, 200)
        self.assertTrue(deleted['deleted'])
        self.missing(resp['id'])

    def test_malformed_and_recovery(self):
        for path, body in [(RESP, b'{'), (CHAT, b'}'), (RESP, dict(input=123)),
                           (RESP, dict(input=[dict(role='user', content=[dict(type='input_image',
                                                                              image_url='https://example.invalid/')])])),
                           (RESP, dict(input='hi', text=dict(format={'type': 'bad'}))),
                           (RESP, dict(input=[dict(type='function_call_output', output='x')]))]:
            code, result = self.w.request(path, body)
            self.assertEqual(code, 400)
            self.assertEqual(result['error']['type'], 'invalid_request_error')
        self.assertEqual(self.turn()['status'], 'completed')

    def test_chat_telemetry_and_tool_parts(self):
        for stream in (False, True):
            self.w.reply('why</think>yes')
            code, data = self.w.request(CHAT, dict(messages=[
                dict(role='user', content='go'),
                dict(role='assistant', content='', tool_calls=[dict(id='f', type='function',
                     function={'name': 'read', 'arguments': '{}'})]),
                dict(role='tool', tool_call_id='f', content=[{'text':'foo'}, {'type':'text','content':'bar'}])],
                stream=stream, stream_options=dict(include_usage=True)))
            self.assertEqual(code, 200, data)
            self.assertIn('foobar', self.w.prompt())
            if stream:
                self.assertTrue(data.endswith('data: [DONE]\n\n'))
                data = json.loads(data.split('\n\n')[-3].removeprefix('data: '))
            usage = data['usage']
            self.assertEqual(usage['completion_tokens_details']['reasoning_tokens'], 3)
            self.assertEqual(usage['prompt_tokens_details']['cached_tokens']>0, stream)


if __name__ == '__main__':
    build()
    unittest.main(verbosity=2)
