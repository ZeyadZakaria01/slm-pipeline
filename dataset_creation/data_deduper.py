import json
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_deduper():

    df = pd.read_json("data/json/augmented.jsonl", lines=True)
    logging.info("Removing Invalid Questions and Answers")

    # Remove invalid rows with invalid questions
    df = df[df["question"].astype(str).str.strip().str.endswith("?")]

    # Remove invalid rows with invalid answers
    df = df[~df["answer"].astype(str).str.strip().str.endswith("?")]

    logging.info("Deduping Data")

    df.drop_duplicates(subset=["question", "answer"], inplace=True)

    df.to_json("data/json/deduped.jsonl", orient="records", lines=True)

    logging.info("Done deduping data")
