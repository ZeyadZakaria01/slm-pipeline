import logging
import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel

from data_collection.data_extractor import data_extractor
from data_processing.data_processor import data_processor
from dataset_creation.dataset_creator import dataset_creator
from training.trainer import trainer
from inference.inferencer import inferencer


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

app = FastAPI(title="GenAI Inference API")


@app.post("/generate")
async def generate_text(request: Request):
    """API endpoint for text generation"""
    prompt = await request.body()
    output = inferencer(prompt.decode("utf-8"))
    return {"output": output}


if __name__ == "__main__":
    logging.info("Welcome End-to-End ML Pipeline")

    # 1st Pipe: Data Collection
    # data_extractor()

    # 2nd Pipe: Data Processing
    # data_processor()

    # 3rd Pipe: Dataset Creation
    # dataset_creator()

    # 4th Pipe: Model Training
    # trainer()

    # 5th Pipe: Model Evaluation
    # Add Automated Evaluation Metrics such as ROUGE and BLEU

    # 6th Pipe: Deployment (API starts here)
    logging.info("Starting API deployment...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

    logging.info("Thank you!")
