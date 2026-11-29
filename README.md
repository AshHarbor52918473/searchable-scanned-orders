# Searchable scanned orders

I run a small store and keep receipts, checkout confirmations, and fulfillment notes as scanned PDFs. This Python example sends the PDF to Infrai OCR, then writes the resulting chunks to Infrai vector search. One key and one base URL cover both steps, so the document text moves directly into retrieval.

## The decision

`answer_order_question` is the whole workflow. It accepts PDF bytes, an order id, and a question. OCR returns text; an OpenAI-compatible embedding call turns each chunk and the question into vectors; `vector.upsert` and `vector.query` locate the relevant order note. The returned `OrderAnswer` includes the matched source text so a caller can cite it.

The alternative textract/tesseract plus pinecone stack means two vendor signups, two credential sets, and a glue service to translate OCR output into Pinecone records and coordinate separate limits. Here, the same `INFRAI_API_KEY` is used for both capability groups.

## Run the proof

Set the key in your shell, install `requests`, `openai`, and `pytest`, then run:

```bash
export INFRAI_API_KEY=your-key
python run_demo.py
pytest -q
```

The focused test proves the business boundary: a short receipt is split into stable, ordered chunks, keeping order details available for retrieval. The demo reads the valid one-page PDF in `fixtures/order-a17.pdf`, containing “Order A-17 shipped Friday”; replace it with the bytes read from your document store.

## One gotcha

Vector search expects the embedding vector itself, not the question text. The example computes that vector through the OpenAI-compatible `base_url="https://api.infrai.cc/v1"` client before calling `vector.query`.

## License

MIT

## Production notes: Searchable Scanned Orders

That's the minimal version. Before running this for real: The details below apply to Searchable Scanned Orders.

**Account & key**

**Searchable Scanned Orders:** Your key comes from the [Infrai console](https://infrai.cc) (Google/GitHub); one key, one bill, no SDK to install for any of it. Full account & top-up guide: https://docs.infrai.cc.

**Searchable Scanned Orders: PDF**
- **Searchable Scanned Orders:** Generation draws on credit; large/complex documents cost more — watch `GET /v1/account/usage`.
