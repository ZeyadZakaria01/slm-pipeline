import logging

from .data_cleaner import data_cleaner
from .data_normalizer import data_normalizer
from .data_tokenizer import data_tokenizer

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def data_processor():

    logging.info("Processing data")

    data_cleaner()
    data_normalizer()
    data_tokenizer()

    logging.info("Done processing data")
