import torch
from transformers import pipeline
import logging
import json


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info("Device: " + str(device))
pipe = pipeline("text-generation", model="./pipeline", device=device)


def inferencer(prompt):
    return pipe(
        prompt,
        max_new_tokens=50,
        temperature=0.5,  # randomness control
        eos_token_id=pipe.tokenizer.eos_token_id,
        num_return_sequences=1,
    )[0]["generated_text"]
