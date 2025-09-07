import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

import pandas as pd
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# Normalization and Lemmatization
def data_normalizer():
    logging.info("Normalizing data")
    # Read Cleaned data
    df = pd.read_json("data/json/cleaned.jsonl", lines=True)

    samle_text = (
        "The striped bats were hanging on their feet and ate the best fishes happily."
    )
    logging.info("Sample Text: " + samle_text)

    """
    Stemming is a process where words are reduced to a root by removing inflection through dropping unnecessary characters, usually a suffix.
    There are several stemming models, including Porter and Snowball.
    But there is a danger of “over-stemming” were words like “universe” and “university” are reduced to the same root of “univers”.
    """
    porter = PorterStemmer()

    logging.info("Stemming [skipped in demo]")
    logging.info(
        "Stemmed sample text: "
        + " ".join([porter.stem(word) for word in samle_text.split()])
    )

    # df["text"] = df["text"].apply(lambda x: " ".join([porter.stem(word) for word in x.split()]))

    """
    Lemmatization
    Unlike stemming, lemmatization performs normalization using vocabulary and morphological analysis of words.
    Lemmatization aims to remove inflectional endings only and to return the base or dictionary form of a word, which is known as the lemma.
    Lemmatization uses a dictionary, which makes it slower than stemming, however the results make much more sense than what you get from stemming.
    Lemmatization is built on WordNet's built-in morphy function, making it an intelligent operation for text analysis.
    A WordNet module is a large and public lexical database for the English language.
    Its aim is to maintain the structured relationship between the words. The WordNetLemmitizer() is the earliest and most widely used function.
    """

    lemmatizer = WordNetLemmatizer()

    logging.info("Lemmatizing")
    logging.info(
        "Lemmatized sample text: "
        + " ".join([lemmatizer.lemmatize(word) for word in samle_text.split()])
    )

    df["text"] = df["text"].apply(
        lambda x: " ".join([lemmatizer.lemmatize(word) for word in x.split()])
    )

    logging.info("Done normalizing data")

    df.to_json("data/json/normalized.jsonl", orient="records", lines=True)
