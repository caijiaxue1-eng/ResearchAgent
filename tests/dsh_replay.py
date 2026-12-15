"""Run the official Harness against a local, scripted Chat Completions endpoint."""
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

PREFIX = 'mcp__researchagent__'
FIXTURES = Path(__file__).resolve().parents[1] / 'research/deep/fixtures'
QUESTIONS = ['对比两篇论文的数据划分和目标被试标签使用情况。', '第二篇用了目标被试的标签吗？']
QUERIES = {'P1': 'leave one subject out held out labels',
           'P2': 'target passenger labeled windows held out session fine tune'}


def model_response(body):
    messages = body['messages']
    question_index = max(i for i, message in enumerate(messages)
                         if message['role'] == 'user' and any(q in str(message['content']) for q in QUESTIONS))
    papers = ['P2'] if QUESTIONS[1] in str(messages[question_index]['content']) else ['P1', 'P2']
    results = [json.loads(m['content']) for m in messages[question_index + 1:] if m['role'] == 'tool']
    if not results:
        return 'list_papers', {}
    assert all(row['ok'] for row in results), results[-1]
    assert [row['paper_id'] for row in results[0]['result'] if row['in_scope']] == papers, (papers, results[0])
    step = len(results) - 1
    value = results[-1]['result']
    if step < 3 * len(papers):
        paper = papers[step // 3]
        if step % 3 == 0:
            return 'search_paper_chunks', {'paper_id': paper, 'query': QUERIES[paper], 'top_k': 1}
        if step % 3 == 1:
            return 'read_paper_chunk', {'paper_id': paper, 'chunk_id': value[0]['chunk_id']}
        return 'register_evidence_span', {'paper_id': paper, 'chunk_id': value['chunk_id'],
                                          'span_id': value['spans'][0]['span_id']}
    if step == 3 * len(papers):
        records = [results[3 * index]['result'] for index in range(1, len(papers) + 1)]
        for record in records:
            if record['paper_id'] == 'P1':
                assert record['page_number'] == 3 and 'No labels from the held-out' in record['quote'], record
            if record['paper_id'] == 'P2':
                assert record['page_number'] == 4 and 'labels from the target passenger' in record['quote'], record
        claims = [{'statement': r['quote'].replace('\n', ' '), 'claim_type': 'fact',
                   'evidence_ids': [r['evidence_id']], 'topic': None} for r in records]
        return 'publish_report', {'answer': {'title': '目标被试标签核对', 'claims': claims, 'limitations': []}}
    return None, '报告已保存，引用 ' + '、'.join(value['evidence_ids'])


class ReplayEndpoint(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try:
            name, response = model_response(body)
        except (AssertionError, KeyError, ValueError, IndexError) as error:
            self.send_error(400, 'Unexpected fixture request', str(error))
            return
        role = {'role': 'assistant'}
        if name:
            role['tool_calls'] = [{'index': 0, 'id': 'call_' + os.urandom(6).hex(), 'type': 'function',
                                   'function': {'name': PREFIX + name, 'arguments': json.dumps(response)}}]
        else:
            role['content'] = response
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for delta, finish in [(role, None), ({}, 'tool_calls' if name else 'stop')]:
            chunk = {'object': 'chat.completion.chunk', 'id': 'chatcmpl-offline', 'model': body['model'],
                     'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
            self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')

    def log_message(self, _format, *_args):
        pass


def run(workspace, env, args, question):
    command = [sys.executable, '-m', 'research.deep.dsh_run', '--workspace', str(workspace), '--json']
    result = subprocess.run([*command, *args, question], env=env, capture_output=True, timeout=120,
                            encoding='utf-8')
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
    final, = [event for event in events if event['type'] == 'final']
    assert final['reason']['kind'] == 'completed', final
    receipt, = [json.loads(event['result'])['result'] for event in events if event['type'] == 'tool_result'
                and '"report_id"' in event.get('result', '')]
    assert receipt['status'] == 'completed' and not receipt['missing_paper_ids'], receipt
    manifest = json.loads((workspace / 'reports' / receipt['report_id'] / 'evidence.json').read_text(encoding='utf-8'))
    assert list(manifest['records']) == receipt['evidence_ids']
    calls = [event for event in events if event['type'] == 'tool_call']
    model_steps = sum(event.get('phase') == 'step_start' for event in events)
    return final['sessionId'], receipt, calls, model_steps


def main():
    with TemporaryDirectory(prefix='researchagent-dsh-replay-') as directory:
        with ThreadingHTTPServer(('127.0.0.1', 0), ReplayEndpoint) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            env = os.environ.copy() | {
                'OPENAI_MODEL': 'research-replay',
                'OPENAI_API_KEY': 'offline-fixture',
                'OPENAI_BASE_URL': f'http://127.0.0.1:{server.server_port}/v1',
            }
            env['DEEPSEEK_API_KEY'] = ''
            workspace = Path(directory)
            flags = ['--pdf', str(FIXTURES / 'demo_cross_subject.pdf'),
                     '--pdf', str(FIXTURES / 'demo_calibration.pdf')]
            first_id, first, first_calls, first_steps = run(workspace, env, flags, QUESTIONS[0])
            second_id, second, second_calls, second_steps = run(workspace, env, ['--session-id', first_id], QUESTIONS[1])
            assert second_id == first_id and first['paper_ids'] == ['P1', 'P2'] and second['paper_ids'] == ['P2']
            assert set(second['evidence_ids']) < set(first['evidence_ids'])
            assert all(call.get('input', {}).get('paper_id', 'P2') == 'P2' for call in second_calls)
            print(json.dumps({'comparison': {'papers': first['paper_ids'], 'tools': len(first_calls),
                                             'model_steps': first_steps},
                              'follow_up': {'papers': second['paper_ids'], 'tools': len(second_calls),
                                            'model_steps': second_steps},
                              'same_session': True}, ensure_ascii=False, indent=2))
            server.shutdown()


if __name__ == '__main__':
    main()
