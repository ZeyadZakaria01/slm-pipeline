import requests
from bs4 import BeautifulSoup
import json
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def web_scrapper(urls):
    for url in urls:
        logging.info(f"Fetching data from {url}")
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.text, "html.parser")
        except Exception as e:
            # logging.error(e)
            logging.error(f"Failed to fetch data from {url}")
            continue
        txt = soup.get_text(separator="\n", strip=True)
        title = soup.title.text if soup.title else "No title found"
        meta_description_tag = soup.find("meta", attrs={"name": "description"})
        meta_description = (
            meta_description_tag["content"]
            if meta_description_tag
            else "No meta description found"
        )
        data = {
            "text": txt,
            "source": {"type": "web", "url": url},
            "metadata": {
                "title": title,
                "meta_description": meta_description,
            },
        }

        # Save to json
        with open(f"data/json/extracted.jsonl", "a") as f:
            f.write(json.dumps(data) + "\n")

    logging.info("Done fetching data from web ")
