from youtube_transcript_api import YouTubeTranscriptApi
from pytube import extract
import json
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def yt_transcript_extractor(urls):
    ytt_api = YouTubeTranscriptApi()
    for url in urls:
        logging.info(f"Fetching transcript for {url}")
        try:
            id = extract.video_id(url)
            fetched_transcript = ytt_api.fetch(id)
        except Exception as e:
            # logging.error(e)
            logging.error(f"Failed to fetch transcript for {url}")
            continue
        transcript = {
            "text": " ".join([snippet.text for snippet in fetched_transcript]),
            "source": {"type": "yt", "url": url},
            "metadata": {
                "video_id": fetched_transcript.video_id,
                "language": fetched_transcript.language,
                "language_code": fetched_transcript.language_code,
                "is_generated": fetched_transcript.is_generated,
            },
        }
        # Save to json
        with open(f"data/json/extracted.jsonl", "a") as f:
            f.write(json.dumps(transcript) + "\n")

    logging.info("Done fetching transcripts")
