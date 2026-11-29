import os
from pathlib import Path

from src.ecommerce_rag import InfraiClient, answer_order_question


if __name__ == "__main__":
    client = InfraiClient(os.environ["INFRAI_API_KEY"])
    pdf = (Path(__file__).resolve().parent / "fixtures" / "order-a17.pdf").read_bytes()
    result = answer_order_question(pdf, "A-17", "When did it ship?", client)
    print(f"{result.order_id}: {result.answer}")
