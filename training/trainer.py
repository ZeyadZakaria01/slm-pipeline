import torch
import logging
import json
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTConfig, SFTTrainer
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def trainer():
    logging.info("Fine-Tuning Model")

    with open("config/config.json", "r") as f:
        config = json.load(f)

    logging.info("Loading dataset")
    dataset = load_dataset(
        "json",
        data_files={
            "train": "data/dataset/train.json",
            "validation": "data/dataset/val.json",
            "test": "data/dataset/test.json",
        },
    )
    logging.info("Dataset has been loaded successfully")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"], use_fast=True, token=config["hf_token"]
    )
    tokenizer.add_special_tokens({"pad_token": "<|PAD|>"})
    tokenizer.padding_side = "right"

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,  # Activate 4-bit precision loading
        bnb_4bit_use_double_quant=True,  # Activate Double Quantization
        bnb_4bit_quant_type="nf4",  # Use NF4 quantization
        bnb_4bit_compute_dtype=torch.bfloat16,  # Set compute dtype for matrix multiplications
    )

    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        quantization_config=quantization_config,
        device_map="auto",
        token=config["hf_token"],
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.5,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.resize_token_embeddings(len(tokenizer))

    sft_config = SFTConfig(
        dataset_text_field="text",
        packing=False,
        fp16=False,  # specify bf16=True instead when training on GPUs that support bf16 else fp16
        bf16=True,
        do_eval=True,
        gradient_accumulation_steps=1,
        learning_rate=1e-5,
        log_level="info",
        logging_steps=1,
        logging_strategy="steps",
        num_train_epochs=1,
        output_dir="output",
        overwrite_output_dir=True,
        per_device_train_batch_size=1,  # originally set to 8
        per_device_eval_batch_size=1,  # originally set to 8
        save_strategy="epoch",
        save_total_limit=2,
        seed=42,
        report_to="tensorboard",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )
