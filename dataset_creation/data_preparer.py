from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
import json
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_preparer():

    logging.info("Prepping data and Applying Chat Templates")

    with open("config/config.json", "r") as f:
        config = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"], token=config["hf_token"]
    )

    df = pd.read_json("data/json/deduped.jsonl", lines=True)

    def chat_template(qa):
        messages = [
            {
                "role": "system",
                "content": "You are a precise information extraction AI. Answer the user's question using ONLY the provided context. You MUST cite the source and metadata of your answer",
            },
            {"role": "user", "content": qa["question"]},
            {
                "role": "assistant",
                "content": "Answer: "
                + qa["answer"]
                + "\nContext: "
                + qa["context"]
                + "\nSource: "
                + str(qa["metadata"])
                + "\nMetadata: "
                + str(qa["metadata"]),
            },
        ]
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

    df["text"] = df.apply(chat_template, axis=1)

    # Save to JSONL
    df.to_json("data/json/prepared.jsonl", orient="records", lines=True)

    logging.info("Done preparing data")
