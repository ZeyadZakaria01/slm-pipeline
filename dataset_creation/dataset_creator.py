import logging

from .data_augmenter import data_augmenter
from .data_deduper import data_deduper
from .data_preparer import data_preparer
from .data_splitter import data_splitter

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def dataset_creator():

    logging.info("Creating dataset")

    data_augmenter()
    data_deduper()
    data_preparer()
    data_splitter()

    logging.info("Done creating dataset")
