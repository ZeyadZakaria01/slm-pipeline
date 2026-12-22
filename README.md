# Small LLM Fine-Tuning Pipeline

Builds a question-answering dataset from web pages, PDFs and YouTube transcripts, then fine-tunes Llama 3 8B Instruct on it with QLoRA. The example domain is generative AI.

This is a learning project. Data collection and processing run from Python scripts, training was run in a Colab notebook (1 epoch on 113 examples), and evaluation is not implemented.

## How it works

| Stage | Code | What it does |
|---|---|---|
| Collection | `data_collection/` | Extracts text with BeautifulSoup, pdfplumber and youtube-transcript-api |
| Processing | `data_processing/` | Lowercases, lemmatizes and splits text into chunks of up to 512 characters |
| Dataset | `dataset_creation/` | Generates QA pairs with `lmqg/t5-large-squad-qg-ae`, removes invalid and duplicate pairs, applies the Llama chat template, splits into train, validation and test sets |
| Training | `training/trainer.ipynb` | Fine-tunes with 4-bit NF4 quantization and LoRA (r=16) |
| Inference | `main.py`, `inference/` | FastAPI `POST /generate` endpoint for a local model |

## Setup

You need Python 3.13. Dataset creation and training also need a Hugging Face token with access to [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct). Training needs an NVIDIA GPU with bf16 support.

```bash
git clone https://github.com/ZeyadZakaria01/slm-pipeline.git
cd slm-pipeline
python3.13 -m venv .venv
source .venv/bin/activate

pip install accelerate==1.10.1 beautifulsoup4==4.13.5 bitsandbytes==0.46.1 \
  datasets==4.0.0 fastapi==0.116.1 langchain==0.3.27 nltk==3.9.1 \
  pandas==2.3.2 pdfplumber==0.11.7 peft==0.17.1 pytube==15.0.0 \
  requests==2.32.5 scikit-learn==1.7.1 tensorboard torch==2.8.0 \
  transformers==4.56.0 trl==0.22.2 uvicorn==0.35.0 youtube-transcript-api==1.2.2

python -m nltk.downloader stopwords
mkdir -p data/json data/dataset
```

`requirements.txt` is a Conda export from Windows, kept as a record of the original environment.

## Configuration

Edit `config/config.json`:

| Field | Purpose |
|---|---|
| `hf_token` | Hugging Face access token |
| `model_id` | Base model to fine-tune |
| `sources` | Lists of `youtube` links, web `urls` and `pdfs` paths |

`target_domain` and `use_case` are descriptive only; the code does not read them.

**This file is tracked by Git. Do not commit your token.**

## Usage

Run each stage from the repository root.

**1. Collect the text**

```bash
python -c "from data_collection.data_extractor import data_extractor; data_extractor()"
```

Results are appended to `data/json/extracted.jsonl`. Delete that file before collecting again.

**2. Clean and chunk it**

```bash
python -c "from data_processing.data_processor import data_processor; data_processor()"
```

**3. Create the dataset**

```bash
python -c "from dataset_creation.dataset_creator import dataset_creator; dataset_creator()"
```

This writes `train.json`, `val.json` and `test.json` to `data/dataset/`.

**4. Train**

Open `training/trainer.ipynb` in Colab. Change the Drive path and the input file path to match your setup, and add `HF_TOKEN` to Colab secrets.

**5. Serve a model**

Put a Transformers text-generation model in `./pipeline`, then start the API:

```bash
python main.py
```

In a second terminal, send a prompt:

```bash
curl -X POST http://localhost:8000/generate --data "What is generative AI?"
```

The response is JSON with an `output` field.
