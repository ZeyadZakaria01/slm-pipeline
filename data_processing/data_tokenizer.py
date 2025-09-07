import json
import logging
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_tokenizer():
    logging.info("Tokenizing data")

    # Read Normalized data
    with open("data/json/normalized.jsonl", "r") as f:
        data = [json.loads(line) for line in f]

    def chunking(text):
        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=12)
        return splitter.split_text(text)

    chunked = []
    for item in data:
        chunks = chunking(item["text"])
        for chunk in chunks:
            chunked.append(
                {"text": chunk, "source": item["source"], "metadata": item["metadata"]}
            )

    # Save tokenized data
    with open("data/json/tokenized.jsonl", "w") as f:
        for item in chunked:
            f.write(json.dumps(item) + "\n")

    logging.info("Done tokenizing data")
