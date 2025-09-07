# Small LLM Fine-Tuning Pipeline

This project implements an end-to-end pipeline for **fine-tuning and serving a small language model (≤8B parameters)** on domain-specific data. The pipeline includes data collection, preprocessing, training, and deployment components.

⚠️ **Note**: The **evaluation and benchmarking module is still under development**.

---

## Requirements

-   **Python 3.13**
-   **Conda environment**

---

## Installation & Setup

```bash
# Clone the repository
git clone https://github.com/ZeyadZakaria01/slm-pipeline.git
cd slm-pipeline

# Create conda environment from requirements file
conda create --name slm-pipeline --file requirements.txt

# Activate the environment
conda activate slm-pipeline

# Run the main pipeline
python main.py
```

---

## Features

-   **Data Collection**: Web scraping, PDF extraction, metadata handling
-   **Data Processing**: Cleaning, deduplication, normalization, tokenization
-   **Dataset Preparation**: Automatic QA-pair generation, formatting for training
-   **Fine-Tuning**: LoRA/QLoRA-based efficient training
-   **Deployment**: Model serving via API endpoint with monitoring
-   **Orchestration**: Workflow automation with CI/CD support

---

## Configuration

The pipeline uses a `config/config.json` file to control its behavior.  
Key fields include:

-   **`target_domain`** – Defines the subject area the model is being specialized on.
-   **`use_case`** – Specifies the application (e.g., QA, summarization).
-   **`hf_token`** – Authentication token for accessing Hugging Face models.
-   **`model_id`** – Base model identifier for fine-tuning.
-   **`sources`** – Input data sources, including:
    -   **YouTube links** for transcript extraction
    -   **Web URLs** for scraping
    -   **PDF documents** for structured extraction

This modular configuration allows easy adaptation of the pipeline to new domains and tasks without modifying the core code.

---

## Status

-   ✅ Data ingestion and preprocessing
-   ✅ Fine-tuning pipeline
-   ✅ Deployment setup
-   🚧 Evaluation and benchmarking (in progress)
