import json
import logging
from transformers import pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_augmenter():

    logging.info("Augmenting data")

    with open("data/json/tokenized.jsonl", "r") as f:
        data = [json.loads(line) for line in f]

    with open("config/config.json", "r") as f:
        config = json.load(f)

    pipe = pipeline(
        "text2text-generation", "lmqg/t5-large-squad-qg-ae", token=config["hf_token"]
    )

    chunks_num = len(data)
    logging.info(f"Number of chunks: {chunks_num}")

    with open("data/json/augmented.jsonl", "w") as f:
        for i, item in enumerate(data):
            logging.info(f"Augmenting chunk {i+1}/{chunks_num}")
            question = pipe("generate question: " + item["text"])[0]["generated_text"]
            answer = pipe("generate answer: " + item["text"])[0]["generated_text"]
            augmented = {
                "question": question,
                "answer": answer,
                "source": item["source"],
                "metadata": item["metadata"],
                "context": item["text"],
            }
            f.write(json.dumps(augmented) + "\n")

    logging.info("Done augmenting data")
