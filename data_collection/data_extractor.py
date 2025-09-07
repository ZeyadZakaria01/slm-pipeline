import json
import logging
from .web_scrapper import web_scrapper
from .pdf_extractor import pdf_extractor
from .yt_transcript_extractor import yt_transcript_extractor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# Extract data from sources
def data_extractor():

    logging.info("Extracting data")
    with open("config/config.json", "r") as f:
        config = json.load(f)

    web_scrapper(config["sources"]["urls"])
    pdf_extractor(config["sources"]["pdfs"])
    yt_transcript_extractor(config["sources"]["youtube"])

    logging.info("Done extracting data")
