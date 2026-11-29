import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ecommerce_rag import chunks


def test_ocr_serializes_pdf_bytes(monkeypatch):
    import base64
    import json
    from types import SimpleNamespace
    from src.ecommerce_rag import InfraiClient

    pdf = b'%PDF-1.4\n\xff\x00'

    def request(**kwargs):
        body = json.loads(json.dumps(kwargs['json']))
        assert base64.b64decode(body['pdf']) == pdf
        assert body['lang'] == 'eng'
        assert body['quality'] == 'balanced'
        return SimpleNamespace(status_code=200, json=lambda: {'ok': True, 'data': {'text': 'receipt'}})

    monkeypatch.setattr('src.ecommerce_rag.requests.request', request)
    assert InfraiClient('test-key').ocr(pdf) == 'receipt'


def test_chunks_keep_order_details_together():
    text = "order A-17 shipped Friday tracking ZX9"
    assert chunks(text, size=3) == ["order A-17 shipped", "Friday tracking ZX9"]


def test_query_requires_order_filter(monkeypatch):
    from src.ecommerce_rag import InfraiClient

    client = InfraiClient('test-key')
    bodies = []
    monkeypatch.setattr(client, '_post', lambda path, body: bodies.append(body) or {'matches': []})
    client.query('temporary', [1.0], order_id='A-17')
    assert bodies[0]['filter'] == {'order_id': 'A-17'}


def test_workflow_cleans_collection_on_success_and_failure(monkeypatch):
    from types import SimpleNamespace
    import pytest
    import src.ecommerce_rag as workflow

    embedding = SimpleNamespace(data=[SimpleNamespace(embedding=[1.0])])
    monkeypatch.setattr(workflow, 'OpenAI', lambda **kw: SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **kw: embedding)))

    class Client:
        api_key = 'test-key'

        def __init__(self, fail=False):
            self.fail = fail
            self.created = []
            self.deleted = []

        def ocr(self, pdf):
            return 'shipped Friday'

        def create_collection(self, collection, dimension):
            self.created.append(collection)
            assert dimension == 1

        def upsert(self, collection, vectors):
            if self.fail:
                raise ValueError('upsert failed')

        def query(self, collection, embedding, *, order_id):
            assert order_id == 'A-17'
            return [{'metadata': {'text': 'shipped Friday'}}]

        def delete_collection(self, collection):
            self.deleted.append(collection)

    first = Client()
    assert workflow.answer_order_question(b'pdf', 'A-17', 'when?', first).answer == 'shipped Friday'
    second = Client(fail=True)
    with pytest.raises(ValueError, match='upsert failed'):
        workflow.answer_order_question(b'pdf', 'A-17', 'when?', second)
    assert first.created == first.deleted
    assert second.created == second.deleted
    assert first.created != second.created
