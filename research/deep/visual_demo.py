"""Synthetic, reproducible figure demonstration without a remote vision provider."""
import base64
import json
from pathlib import Path

from .demo import DemoDownloader, DemoProvider, DeepDemoModel, _answer, _request, _result
from .documents import check_pdf


FIGURE_TASK = '根据合成论文的 Figure 1 讲解 EEG 与视觉双分支结构，并重画网络架构。'
CLAIM = 'EEG 编码器和视觉编码器分别连接到融合模块，融合模块再连接到分类器。'


class FigureDemoProvider(DemoProvider):
    stable_id = 'fixture:eeg-vision-architecture'

    def search(self, query, limit):
        if query.startswith('fixture:') and query != self.stable_id:
            return []
        return [self.get_paper(self.stable_id)]

    def get_paper(self, stable_id):
        return super().get_paper(stable_id).model_copy(update={
            'work_id': self.stable_id, 'version_id': self.stable_id,
            'title': 'Synthetic EEG and vision architecture',
            'abstract': 'A synthetic two-branch EEG and vision architecture with Figure 1.',
            'pdf_url': 'https://arxiv.org/pdf/fixture-eeg-vision-architecture',
        })


class FigureDemoDownloader(DemoDownloader):
    def download(self, paper, budget):
        data = Path(__file__).with_name('fixtures').joinpath('architecture.pdf').read_bytes()
        check_pdf(data)
        budget.use('pdf_downloads')
        budget.use('download_bytes', len(data))
        return data, paper.pdf_url


class FigureDemoVision:
    model = 'deterministic-figure-fixture'

    def invoke(self, messages, tools):
        image = messages[1]['content'][1]['image_url']['url'].split(',', 1)[1]
        if not base64.b64decode(image).startswith(b'\x89PNG'):
            raise ValueError('Demo expected a rendered PNG')
        return _answer({
            'located': True, 'figure_label': 'Figure 1',
            'summary': 'The EEG and vision encoders feed Fusion, then a Classifier.',
            'nodes': [{'id': name, 'label': label} for name, label in
                      [('eeg', 'EEG encoder'), ('vision', 'Visual encoder'), ('fusion', 'Fusion'), ('output', 'Classifier')]],
            'edges': [{'source': src, 'target': dst} for src, dst in
                      [('eeg', 'fusion'), ('vision', 'fusion'), ('fusion', 'output')]],
            'visible_details': [],
            'uncertainties': ['The diagram does not label the fusion operator.'],
        })


class FigureDemoModel(DeepDemoModel):
    def invoke(self, messages, tools):
        last = messages[-1]
        stage = last.get('tool_call_id')
        if not tools and 'You review whether' in messages[0]['content']:
            return super().invoke(messages, tools)
        if self.role == 'reader':
            if stage == 'pdf':
                return _request('locate', 'search_paper_visuals', paper_id='P1', kind='figure', query='Figure 1')
            if stage == 'locate':
                page = _result(last)[0]['page_number']
                return _request('figure', 'read_paper_figure', paper_id='P1', page_number=page,
                                figure_label='Figure 1', question='What are the modules and directed connections?')
            if stage == 'figure':
                return _request('register', 'register_figure_evidence', paper_id='P1', figure_id=_result(last)['figure_id'])
            if stage == 'register':
                return _request('evidence-read', 'read_evidence', evidence_id=_result(last)['evidence_id'])
            if stage == 'evidence-read':
                return _answer({'summary': '已读取合成论文的图 1。', 'paper_ids': ['P1'],
                                'findings': [{'claim': CLAIM, 'evidence_ids': [_result(last)['evidence_id']]}]})
        if self.role == 'main':
            if stage == 'search-delegate':
                return _request('delegate', 'delegate_task', agent_type='reader', task=FIGURE_TASK,
                                paper_ids=_result(last)['paper_ids'])
            if stage in ('evidence-read', 'claim-delegate'):
                item = next(_result(message) for message in messages if message.get('tool_call_id') == 'evidence-read')
                claim = {'statement': CLAIM, 'claim_type': 'fact', 'evidence_ids': [item['evidence_id']]}
                if stage == 'evidence-read' and self.exaggerated:
                    return _request('claim-delegate', 'delegate_task', agent_type='reviewer', task='核对图中的箭头方向。',
                                    paper_ids=['P1'], claims=[claim])
                return _answer({'title': '离线网络架构图验收', 'claims': [claim],
                                'limitations': ['合成样本。图中未标明具体的融合算子。']})
        return super().invoke(messages, tools)
