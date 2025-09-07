import pdfplumber
import logging
import json

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def pdf_extractor(paths):
    for path in paths:
        logging.info(f"Extracting text from {path}")
        try:
            with pdfplumber.open(path) as pdf:
                metadata = pdf.metadata
                text = " ".join([page.extract_text(layout=True) for page in pdf.pages])
        except Exception as e:
            # logging.error(e)
            logging.error(f"Failed to extract text from {path}")
            continue

        data = {
            "text": text,
            "source": {"type": "pdf", "path": path},
            "metadata": metadata,
        }

        # Save to json
        with open(f"data/json/extracted.jsonl", "a") as f:
            f.write(json.dumps(data) + "\n")

    logging.info("Done extracting text from pdfs")
