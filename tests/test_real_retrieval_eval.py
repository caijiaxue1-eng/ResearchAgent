import unittest

from retrieval.evaluate_real import bind_gold, score


class RealRetrievalEvalTests(unittest.TestCase):
    def test_overlap_counts_as_one_evidence_target(self):
        query = {'id': 'Q1', 'text': 'Compare the scores', 'paper': 'P1', 'targets': [
            {'page': 5, 'anchors': ['81.89 %']}, {'page': 6, 'anchors': ['55.55 %']},
        ]}
        indexes = {'P1': [
            {'page_number': 5, 'chunk_id': 'C1', 'text': '81.89%'},
            {'page_number': 5, 'chunk_id': 'C2', 'text': '81.89 %'},
            {'page_number': 6, 'chunk_id': 'C3', 'text': '55.55%'},
            {'page_number': 7, 'chunk_id': 'C4', 'text': '81.89% and 55.55%'},
        ]}
        groups = bind_gold([query], indexes)['Q1']
        self.assertEqual(groups, [['C1', 'C2'], ['C3']])
        self.assertEqual(score([{'chunk_id': 'C4'}, {'chunk_id': 'C1'}, {'chunk_id': 'C2'}], groups),
                         {'recall_at_k': 0.5, 'mrr_at_k': 0.5})

    def test_bad_gold_page_cannot_silently_lower_recall(self):
        query = {'id': 'Q1', 'text': 'Question', 'paper': 'P1',
                 'targets': [{'page': 5, 'anchors': ['88.8%']}]}
        with self.assertRaisesRegex(ValueError, 'Annotated evidence is missing for Q1'):
            bind_gold([query], {'P1': [{'page_number': 6, 'chunk_id': 'C1', 'text': '88.8%'}]})
