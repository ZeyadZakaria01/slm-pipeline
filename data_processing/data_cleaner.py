import nltk

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_cleaner():
    logging.info("Cleaning data")

    # Read Extracted data
    df = pd.read_json("data/json/extracted.jsonl", lines=True)

    sample_txt = "Generative artificial intelligence is a type of AI that can create new content and ideas, including conversations, stories, images, videos, and music."
    logging.info("Sample Text: " + sample_txt)

    # Step 1: Lowercase
    logging.info("Lowercasing")
    logging.info("Lowercased sample text: " + sample_txt.lower())

    df["text"] = df["text"].apply(lambda x: x.lower())

    # Tokenize into words?
    logging.info("Tokenizing into words")
    sample_words = word_tokenize(sample_txt)
    logging.info("Tokenized sample text: " + str(sample_words))

    df["text"] = df["text"].apply(lambda x: word_tokenize(x))

    # Step 2: Filter Out Punctuation
    logging.info("Filtering out Punctuation [skipped in demo]")
    logging.info(
        "Filtered sample text: "
        + str([word for word in sample_words if word.isalpha()])
    )
    # df["text"] = df["text"].apply(lambda x: [word for word in x if word.isalpha()])

    # Step 3: Stopwords/Stemming
    logging.info("Removing Stopwords [skipped in demo]")
    stop_words = set(stopwords.words("english"))
    logging.info(
        "Removed stopwords: "
        + str([word for word in sample_words if word not in stop_words])
    )

    # df["text"] = df["text"].apply(lambda x: [word for word in x if word not in stop_words])

    df["text"] = df["text"].apply(lambda x: " ".join(x))
    df.to_json("data/json/cleaned.jsonl", orient="records", lines=True)

    logging.info("Done cleaning data")
