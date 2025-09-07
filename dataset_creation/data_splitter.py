import pandas as pd
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_splitter():
    logging.info("Splitting data")
    df = pd.read_json("data/json/prepared.jsonl", lines=True)

    train, test = train_test_split(df, test_size=0.2, random_state=42)
    val, test = train_test_split(df, test_size=0.4, random_state=42)

    train.to_json("data/dataset/train.json", orient="records")
    val.to_json("data/dataset/val.json", orient="records")
    test.to_json("data/dataset/test.json", orient="records")

    logging.info("Done splitting data")
