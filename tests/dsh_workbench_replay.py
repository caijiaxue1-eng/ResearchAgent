"""Replay native Harness roles through the public Workbench HTTP endpoints."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from memory.store import MemoryStore
from research.deep.dsh_workflow import native_turn
from research.deep.workbench import Workbench, make_server
from tests import dsh_replay

COMPARE = dsh_replay.QUESTIONS[0]
FOLLOW_UP = dsh_replay.QUESTIONS[1]
FALSE_CLAIM = '研究 A 在训练时使用了目标被试的标签。'


def fixture_model(body):
    tools = {row['function']['name'].removeprefix(dsh_replay.PREFIX) for row in body.get('tools', [])}
    user = ' '.join(str(message['content']) for message in body['messages'] if message['role'] == 'user')
    results = []
    for message in body['messages']:
        if message['role'] == 'tool':
            row = json.loads(message['content'].removeprefix('Error: '))
            assert row['ok'], row
            results.append(row['result'])
    step = len(results)
    if 'submit_reviews' in tools:
        assert not tools.intersection({'submit_draft', 'register_evidence_span', 'search_papers', 'list_papers'})
        if not step:
            return 'get_claims', {}
        claims = results[0]
        ids = list(dict.fromkeys(eid for claim in claims for eid in claim['evidence_ids']))
        if step <= len(ids):
            return 'read_evidence', {'evidence_id': ids[step - 1]}
        if step == len(ids) + 1:
            reviews = [{'claim_id': c['claim_id'], 'evidence_ids': c['evidence_ids'],
                        'verdict': 'contradicted' if c['statement'] == FALSE_CLAIM else 'supported',
                        'reason': '原文说明未使用目标被试标签。' if c['statement'] == FALSE_CLAIM else '论述逐字对应证据。'}
                       for c in claims]
            return 'submit_reviews', {'answer': {'reviews': reviews}}
        return None, '审查完毕。'
    if 'Test stage budget' in user:
        return 'would_continue', {}
    if not tools.intersection({'submit_draft', 'submit_reviews'}):
        assert 'READY' in user
        return None, 'READY'
    assert 'submit_draft' in tools and 'publish_report' not in tools and 'submit_reviews' not in tools
    if not step:
        return 'list_papers', {}
    papers = ['P2'] if FOLLOW_UP in user else ['P1', 'P2']
    assert [p['paper_id'] for p in results[0] if p['in_scope']] == papers
    reading = step - 1
    if reading < len(papers) * 3:
        paper = papers[reading // 3]
        if reading % 3 == 0:
            return 'search_paper_chunks', {'paper_id': paper, 'query': dsh_replay.QUERIES[paper], 'top_k': 1}
        if reading % 3 == 1:
            return 'read_paper_chunk', {'paper_id': paper, 'chunk_id': results[-1][0]['chunk_id']}
        return 'register_evidence_span', {'paper_id': paper, 'chunk_id': results[-1]['chunk_id'],
                                          'span_id': results[-1]['spans'][0]['span_id']}
    if reading == len(papers) * 3:
        records = results[3::3]
        claims = [{'statement': row['quote'].replace('\n', ' '), 'claim_type': 'fact',
                   'evidence_ids': [row['evidence_id']], 'topic': None} for row in records]
        if COMPARE in user:
            claims.append({'statement': FALSE_CLAIM, 'claim_type': 'fact', 'evidence_ids': claims[0]['evidence_ids'], 'topic': None})
        return 'submit_draft', {'answer': {'title': '目标被试标签核对', 'claims': claims, 'limitations': []}}
    return None, '草稿已提交。'


def main():
    fail_once = True

    def with_failure(body):
        nonlocal fail_once
        if fail_once and any(t['function']['name'].endswith('__submit_reviews') for t in body.get('tools', [])):
            fail_once = False
            raise ValueError('Simulated interruption before review')
        return fixture_model(body)

    with TemporaryDirectory(prefix='research-native-workbench-') as directory:
        with ThreadingHTTPServer(('127.0.0.1', 0), dsh_replay.ReplayEndpoint) as endpoint:
            Thread(target=endpoint.serve_forever, daemon=True).start()
            config = {'DEEPSEEK_API_KEY': '', 'OPENAI_MODEL': 'research-replay', 'OPENAI_API_KEY': 'fixture-key',
                      'OPENAI_BASE_URL': f'http://127.0.0.1:{endpoint.server_port}/v1'}
            app = Workbench(Path(directory), engine='harness')
            with patch.dict('os.environ', config), patch.object(dsh_replay, 'model_response', with_failure):
                with make_server(app, 0) as server:
                    Thread(target=server.serve_forever, daemon=True).start()
                    try:
                        result = exercise(f'http://127.0.0.1:{server.server_port}')
                        store = MemoryStore(Path(directory) / 'memory' / 'research.sqlite')
                        assert store.ranked('目标被试标签', memory_type='episodic', limit=2, verified_only=True)
                    finally:
                        server.shutdown()
                        app.close()
                check_budget(Path(directory))
                result['native_stage_budget_verified'] = True
                print(json.dumps(result, ensure_ascii=False, indent=2))
            endpoint.shutdown()


def check_budget(directory):
    events = []
    try:
        native_turn(directory, 'probe', 'Test stage budget.', lambda actor, name, **data: events.append((name, data)),
                    max_steps=1)
    except RuntimeError:
        assert sum(name == 'model_request' for name, _ in events) == 1
        assert events[-1][1]['error_code'] == 'MODEL_STEP_LIMIT'
    else:
        raise AssertionError('The native step policy allowed a second request.')


def exercise(origin):
    http = build_opener(ProxyHandler({}))

    def request(path, body=None, mime='application/json'):
        request = Request(origin + path, data=body, headers={'Origin': origin, 'Content-Type': mime})
        with http.open(request, timeout=70 if path == '/api/model/probe' else 15) as response:
            data = response.read()
            return json.loads(data) if response.headers.get_content_type() == 'application/json' else data

    def submit(path, data):
        return request(path, json.dumps(data, ensure_ascii=False).encode())

    def wait():
        deadline = monotonic() + 120
        while monotonic() < deadline:
            job = request('/api/state')['job']
            if job['status'] != 'running':
                return job
            sleep(0.1)
        raise TimeoutError('Research job did not finish.')

    assert submit('/api/model/probe', {})['ok']
    names = ('demo_cross_subject.pdf', 'demo_calibration.pdf')
    ids = [request('/api/documents?name=' + quote(name), (dsh_replay.FIXTURES / name).read_bytes(),
                   'application/pdf')['id'] for name in names]
    submit('/api/jobs', {'task': COMPARE, 'local_only': True, 'paper_ids': ids, 'memory': True})
    failed = wait()
    assert failed['status'] == 'failed' and failed['resumable'] and not failed['report_id'], failed
    submit('/api/jobs/resume', {'job_id': failed['id']})
    done = wait()
    assert done['status'] == 'completed', done
    trace = request(f"/api/trace?job={done['id']}")['events']
    assert sum(e['actor'] == 'reader' and e['event'] == 'delegated' for e in trace) == 1, trace
    report = request('/api/report?run=' + done['report_id'])
    assert report['status'] == 'completed' and report['metrics']['citations'] == 2, report
    assert [(c['statement'], c['verdict']) for c in report['withheld']] == [(FALSE_CLAIM, 'contradicted')]
    assert '子任务执行' in request(report['report_url']).decode()
    assert request('/api/trace?run=' + done['report_id'])['events']
    submit('/api/jobs', {'task': FOLLOW_UP, 'conversation_id': done['conversation_id'], 'memory': True})
    follow = wait()
    assert follow['status'] == 'completed', follow
    report = request('/api/report?run=' + follow['report_id'])
    sources = [item for item in report['evidence'].values() if item['cited']]
    assert sources and {(item['paper_id'], item['page']) for item in sources} == {('P2', 4)}, report
    assert request(sources[0]['source_url'].split('#')[0]) == (dsh_replay.FIXTURES / names[1]).read_bytes()
    return {'reviewer_resumed_without_restarting_reader': True, 'contradicted_claim_withheld': True,
            'follow_up_citation': 'P2, PDF page 4', 'original_pdf_verified': True, 'memory_saved': True}


if __name__ == '__main__':
    main()
