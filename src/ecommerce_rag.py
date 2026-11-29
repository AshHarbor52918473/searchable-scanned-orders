"""Search scanned order documents with one Infrai key and base URL."""

from __future__ import annotations

import base64
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

import requests
from openai import OpenAI


class InfraiError(RuntimeError):
    def __init__(self, code: str, detail: Any, status: int):
        super().__init__(f"Infrai request rejected: {code}")
        self.code, self.detail, self.status = code, detail, status


@dataclass
class OrderAnswer:
    order_id: str
    answer: str
    source: str


class InfraiClient:
    def __init__(self, api_key: str | None = None, base_url: str = "https://api.infrai.cc"):
        self.api_key = api_key or os.environ["INFRAI_API_KEY"]
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, body: dict[str, Any], method: str = "POST") -> dict[str, Any]:
        for attempt in range(4):
            response = requests.request(
                method=method,
                url=f"{self.base_url}{path}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                **({"json": body} if method == "POST" else {"params": body}),
                timeout=30,
            )
            envelope = response.json()
            if not envelope.get("ok"):
                if response.status_code == 429 and attempt < 3:
                    delay = response.headers.get("Retry-After")
                    time.sleep(float(delay) if delay else 2**attempt)
                    continue
                error = envelope.get("error") or {}
                raise InfraiError(error.get("code", "REQUEST_REJECTED"), error, response.status_code)
            if response.status_code >= 500:
                raise RuntimeError(f"Infrai transport failure: {response.status_code}")
            return envelope["data"]
        raise RuntimeError("Infrai request retry budget exhausted")

    def ocr(self, pdf: bytes) -> str:
        data = self._post("/v1/pdf/ocr", {"pdf": base64.b64encode(pdf).decode("ascii"), "lang": "eng", "quality": "balanced"})
        return data["text"]

    def upsert(self, collection: str, vectors: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/v1/vector/upsert", {"collection": collection, "vectors": vectors})

    def create_collection(self, collection: str, dimension: int) -> dict[str, Any]:
        return self._post("/v1/vector/collection/create", {"collection": collection, "dimension": dimension})

    def delete_collection(self, collection: str) -> dict[str, Any]:
        return self._post("/v1/vector/collection/delete", {"collection": collection}, method="DELETE")

    def query(self, collection: str, embedding: list[float], top_k: int = 3, *, order_id: str) -> list[dict[str, Any]]:
        data = self._post(
            "/v1/vector/query",
            {"collection": collection, "embedding": embedding, "top_k": top_k, "filter": {"order_id": order_id}, "include_metadata": True},
        )
        return data.get("matches", data.get("results", []))


def chunks(text: str, size: int = 500) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)] or [""]


def answer_order_question(pdf: bytes, order_id: str, question: str, client: InfraiClient) -> OrderAnswer:
    text = client.ocr(pdf)
    pieces = chunks(text)
    ai = OpenAI(api_key=client.api_key, base_url="https://api.infrai.cc/v1")
    embeddings = [ai.embeddings.create(model="text-embedding-3-small", input=piece).data[0].embedding for piece in pieces]
    collection = f"ecommerce-orders-{uuid.uuid4().hex}"
    client.create_collection(collection, len(embeddings[0]))
    try:
        client.upsert(collection, [{"id": str(i), "values": vector, "metadata": {"order_id": order_id, "text": piece}} for i, (piece, vector) in enumerate(zip(pieces, embeddings))])
        query_vector = ai.embeddings.create(model="text-embedding-3-small", input=question).data[0].embedding
        matches = client.query(collection, query_vector, order_id=order_id)
        source = matches[0].get("metadata", {}).get("text", "") if matches else ""
        return OrderAnswer(order_id, source, source)
    finally:
        client.delete_collection(collection)
