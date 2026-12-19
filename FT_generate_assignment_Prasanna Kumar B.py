import json
from pathlib import Path


OUT = Path(__file__).resolve().parent


notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def md(text):
    notebook["cells"].append(
        {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}
    )


def code(text):
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(True),
        }
    )


md("""# QLoRA Fine-Tuning of Llama 3.1 8B Instruct on an Indian Law Dataset

This notebook implements dataset exploration, cleaning, instruction formatting, 4-bit quantization, QLoRA/PEFT preparation, training, validation-loss logging, and base-versus-fine-tuned inference.

> **Before running:** use a CUDA GPU, accept the Llama 3.1 license on Hugging Face, and set `HF_TOKEN` in the environment. The sample code also supports a Colab/Google Drive setup.

## Recommended environment
- NVIDIA GPU with at least 16 GB VRAM (24 GB or more recommended)
- CUDA-enabled PyTorch
- Python 3.10 or 3.11
- Hugging Face account access to `meta-llama/Llama-3.1-8B-Instruct`
""")

code("""!pip install -q -U "torch>=2.2" "transformers>=4.43" datasets accelerate peft bitsandbytes trl matplotlib pandas pyarrow

import os
import re
import unicodedata
import json
import time
import torch

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
""")

md("""## 1. Data exploration and preprocessing

The loader handles common Indian-law dataset schemas. It first looks for `question`/`answer`, `instruction`/`response`, or `instruction`/`output` pairs and can be adapted to an explicit schema.
""")

code("""from datasets import load_dataset, Dataset

DATASET_ID = "viber1/indian-law-dataset"
DATA_CONFIG = None  # Set to a config name if required

dataset = load_dataset(DATASET_ID) if DATA_CONFIG is None else load_dataset(DATASET_ID, DATA_CONFIG)

print(dataset)
print("Available splits:", list(dataset.keys()))
train_split = "train" if "train" in dataset else next(iter(dataset.keys()))
print("Selected split:", train_split)
print("Column names:", dataset[train_split].column_names)
print("First record:")
print(dataset[train_split][0])
""")

code("""import pandas as pd

raw = dataset[train_split].to_pandas()
display(raw.head(10))

print("Shape:", raw.shape)
print("Missing values:")
print(raw.isna().sum())
print("Duplicate rows:", raw.duplicated().sum())

for column in raw.select_dtypes(include=["object", "string"]).columns:
    empty_count = raw[column].fillna("").astype(str).str.strip().eq("").sum()
    print(f"Empty/whitespace '{column}':", int(empty_count))

lengths = raw.select_dtypes(include=["object", "string"]).apply(
    lambda s: s.fillna("").astype(str).str.len()
)
print("\\nText length summary (characters):")
print(lengths.describe().T)
""")

code("""# Report exact/near duplicate instruction-response pairs after identifying schema columns.
sample = dataset[train_split][0]
print("Available fields:", list(sample.keys()))

def find_column(candidates):
    for candidate in candidates:
        if candidate in raw.columns:
            return candidate
    lower_map = {str(c).lower(): c for c in raw.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise KeyError(f"Could not find a text column from candidates {candidates}")

instruction_col = find_column(["instruction", "question", "prompt", "input", "query"])
response_col = find_column(["response", "answer", "output", "completion", "target"])
print("Instruction column:", instruction_col)
print("Response column:", response_col)

df = raw[[instruction_col, response_col]].copy()
df.columns = ["instruction", "response"]

print("Missing instruction/response:", df[["instruction", "response"]].isna().sum().to_dict())
print("Duplicate instruction-response pairs:", df.duplicated(["instruction", "response"]).sum())
""")

code("""def clean_text(text):
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[\\r\\n]+", " ", text)
    text = re.sub(r"[ \\t]+", " ", text)
    text = text.strip()
    # Normalize curly quotation marks while preserving contractions.
    return text.replace("\\u201c", '"').replace("\\u201d", '"').replace("\\u2018", "'").replace("\\u2019", "'")

df["instruction"] = df["instruction"].map(clean_text)
df["response"] = df["response"].map(clean_text)

# Remove missing, empty, and exact duplicate instruction-response pairs.
df = df.dropna(subset=["instruction", "response"])
df = df[(df["instruction"].str.len() > 0) & (df["response"].str.len() > 0)]
df = df.drop_duplicates(subset=["instruction", "response"], keep="first").reset_index(drop=True)

CHAR_LIMIT = 20_000
df = df[
    (df["instruction"].str.len() <= CHAR_LIMIT)
    & (df["response"].str.len() <= CHAR_LIMIT)
].reset_index(drop=True)

print("Cleaned sample count:", len(df))
print("Remaining duplicate pairs:", df.duplicated(["instruction", "response"]).sum())
display(df.head())
""")

code("""SYSTEM_PROMPT = (
    "You are a careful Indian law assistant. Answer accurately and cite or identify "
    "the relevant statute, constitutional provision, or legal principle when supported "
    "by the context. Do not invent citations or legal advice."
)

def format_llama_instruction(question, answer):
    # Llama 3.1 chat uses a chat template. This explicit text form is useful for
    # reproducibility and is converted to token IDs below.
    return (
        "<s>[INST] "
        + SYSTEM_PROMPT
        + "\\n\\nQuestion: "
        + clean_text(question)
        + " [/INST] "
        + clean_text(answer)
        + " </s>"
    )

df["text"] = [
    format_llama_instruction(question, answer)
    for question, answer in zip(df["instruction"], df["response"])
]

print(df["text"].iloc[0])
""")

code("""from datasets import Dataset

clean_dataset = Dataset.from_pandas(df[["instruction", "response", "text"]], preserve_index=False)
split = clean_dataset.train_test_split(test_size=0.10, seed=42)

train_dataset = split["train"]
eval_dataset = split["test"]

print("Training rows:", len(train_dataset))
print("Validation rows:", len(eval_dataset))
print("Train/validation split:", round(len(train_dataset) / len(clean_dataset), 3),
      round(len(eval_dataset) / len(clean_dataset), 3))
""")

md("""## 2. Model loading and quantization

The base model is loaded in **NF4 4-bit** mode with double quantization and bfloat16 compute when supported. A LoRA configuration is attached to attention projection modules.
""")

code("""MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

# Use a Hugging Face token for a gated model:
# export HF_TOKEN=...
HF_TOKEN = os.getenv("HF_TOKEN")

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    token=HF_TOKEN,
)
base_model.config.use_cache = False
base_model.config.pretraining_tp = 1

print("Loaded:", MODEL_ID)
print("Compute dtype:", compute_dtype)
""")

code("""MAX_LENGTH = 2048

def tokenize_function(examples):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    # Causal-LM labels are input IDs; the Trainer shifts labels internally.
    tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
    return tokenized

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
tokenized_eval = eval_dataset.map(tokenize_function, batched=True, remove_columns=eval_dataset.column_names)

print(tokenized_train[0]["text"] if "text" in tokenized_train.column_names else "Tokenization complete")
print("Train tokenized:", len(tokenized_train), "Eval tokenized:", len(tokenized_eval))
""")

code("""from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model

base_model = prepare_model_for_kbit_training(
    base_model,
    use_gradient_checkpointing=True,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
""")

md("""## 3. Training configuration

Increase `NUM_EPOCHS`, `MAX_STEPS`, or dataset subset size if hardware and time permit. The notebook keeps a 90/10 split and enables best-effort progress logging.
""")

code("""from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

NUM_EPOCHS = 1
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRAD_ACCUMULATION_STEPS = 8

training_args = TrainingArguments(
    output_dir="./llama31-indian-law-qlora",
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=GRAD_ACCUMULATION_STEPS,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="paged_adamw_8bit",
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    gradient_checkpointing=True,
    report_to="none",
)

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    processing_class=tokenizer,
    data_collator=collator,
)

start = time.time()
train_result = trainer.train()
elapsed = time.time() - start

print("Training time (seconds):", round(elapsed, 2))
print("Training time (minutes):", round(elapsed / 60, 2))
print("Training metrics:", train_result.metrics)
""")

code("""metrics = trainer.evaluate()
print("Final validation metrics:", metrics)

trainer.save_model("./llama31-indian-law-qlora/final")
tokenizer.save_pretrained("./llama31-indian-law-qlora/final")

pd.DataFrame(trainer.state.log_history).to_csv("./llama31-indian-law-qlora/training_log.csv", index=False)
""")

code("""import matplotlib.pyplot as plt

logs = pd.DataFrame(trainer.state.log_history)

if "loss" in logs or "eval_loss" in logs:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if "loss" in logs:
        train_logs = logs.dropna(subset=["loss"])
        axes[0].plot(train_logs["step"], train_logs["loss"], marker="o")
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Loss")

    if "eval_loss" in logs:
        eval_logs = logs.dropna(subset=["eval_loss"])
        axes[1].plot(eval_logs["step"], eval_logs["eval_loss"], marker="o", color="tab:red")
        axes[1].set_title("Validation Loss")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Loss")

    plt.tight_layout()
    plt.savefig("./llama31-indian-law-qlora/loss_curves.png", dpi=150)
    plt.show()

gpu_peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
print("Peak GPU memory (GB):", gpu_peak_gb)
""")

md("""## 4. Base versus fine-tuned comparison

Keep the base model for comparison, then load the final PEFT adapters over it.
""")

code("""# The PEFT model is currently fine-tuned. Reload the base model for a fair side-by-side
# comparison, using the same quantization configuration.
base_for_comparison = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    token=HF_TOKEN,
)

from peft import PeftModel
fine_tuned_model = PeftModel.from_pretrained(
    base_for_comparison,
    "./llama31-indian-law-qlora/final",
)
fine_tuned_model.eval()

def generate(model, question, max_new_tokens=256, temperature=0.2):
    prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        + SYSTEM_PROMPT
        + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        + clean_text(question)
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

legal_questions = [
    "What is Article 21 of the Constitution of India?",
    "Explain the doctrine of basic structure.",
    "What is the difference between a writ of habeas corpus and a writ of mandamus?",
    "What are the essential elements of a contract under Indian law?",
    "Who can be held liable for a tort of negligence?",
]

comparison_rows = []
for question in legal_questions:
    print("\\nQUESTION:", question)
    base_output = generate(base_for_comparison, question)
    fine_output = generate(fine_tuned_model, question)
    print("\\nBASE:\\n", base_output)
    print("\\nFINE-TUNED:\\n", fine_output)
    comparison_rows.append({
        "question": question,
        "base_output": base_output,
        "fine_tuned_output": fine_output,
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv("./llama31-indian-law-qlora/base_vs_finetuned.csv", index=False)
display(comparison_df)
""")

md("""## 5. Evaluation rubric

Use the table below for at least five questions. Score each output on a 1–5 scale:

| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| Legal relevance | Mostly off-topic | Partly relevant | Directly relevant |
| Accuracy | Multiple unsupported/wrong claims | Mostly accurate with minor issue | Verified and accurate |
| Completeness | Key elements missing | Main elements present | Comprehensive and structured |
| Hallucination reduction | Severe invented facts | Some unsupported detail | No unsupported facts/cites |

Record the answer, source/date used for verification, and limitations. Never present model output as legal advice.
""")

code("""evaluation_template = pd.DataFrame([
    {
        "question": row["question"],
        "base_relevance": "",
        "base_accuracy": "",
        "base_completeness": "",
        "base_hallucination": "",
        "fine_relevance": "",
        "fine_accuracy": "",
        "fine_completeness": "",
        "fine_hallucination": "",
        "notes": "",
    }
    for row in comparison_rows
])
display(evaluation_template)
evaluation_template.to_csv("./llama31-indian-law-qlora/evaluation_template.csv", index=False)
""")

md("""## 6. Reusable inference

Modify `your_question` and run this cell to generate a fine-tuned response.
""")

code("""your_question = "Explain judicial review in the context of the Indian Constitution."
print(generate(fine_tuned_model, your_question))
""")

md("""## Submission checklist

- [ ] Dataset structure, columns, samples, missing values, duplicates, and empty fields documented
- [ ] Cleaning and 90/10 split statistics recorded
- [ ] Tokenization and 4-bit quantization configuration shown
- [ ] LoRA rank, alpha, dropout, targets, and hyperparameters documented
- [ ] Training and validation losses and learning rate history saved
- [ ] GPU memory and training time recorded
- [ ] At least five base/fine-tuned comparisons completed
- [ ] Responses checked against reliable legal sources
- [ ] Adapter, training log, loss curve, and comparison CSV preserved
""")

with (OUT / "Indian_Law_QLoRA_Assignment.ipynb").open("w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)


try:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
except ImportError as exc:
    raise SystemExit("python-docx is not installed. Run: pip install python-docx") from exc

doc = Document()
doc.core_properties.title = "Fine-Tuning Llama 3.1 8B on an Indian Law Dataset with QLoRA"
doc.core_properties.subject = "QLoRA and PEFT assignment report"

title = doc.add_heading("Fine-Tuning Llama 3.1 8B Instruct on an Indian Law Dataset Using QLoRA", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle = doc.add_paragraph("Assignment Report")
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph("Model: meta-llama/Llama-3.1-8B-Instruct")
doc.add_paragraph("Dataset: viber1/indian-law-dataset")
doc.add_paragraph("Method: 4-bit NF4 quantization, LoRA, PEFT, supervised instruction tuning")

doc.add_heading("A. Introduction", 1)
doc.add_paragraph(
    "This assignment fine-tunes Llama 3.1 8B Instruct on an Indian-law instruction dataset "
    "using QLoRA. Instruction tuning teaches the model to follow a legal question with an "
    "appropriate answer. QLoRA combines 4-bit NF4 model quantization with small trainable "
    "LoRA adapter matrices, while freezing the base weights. PEFT is used to insert and train "
    "those adapters efficiently."
)
doc.add_paragraph(
    "The deliverable notebook performs dataset loading and inspection, missing-value and "
    "duplicate removal, whitespace cleanup, quotation normalization, prompt formatting, "
    "train/validation splitting, quantization, PEFT configuration, fine-tuning, logging, "
    "inference, and base-versus-adapter comparison."
)

doc.add_heading("B. Dataset Description", 1)
doc.add_paragraph(
    "Source: Hugging Face dataset viber1/indian-law-dataset "
    "(https://huggingface.co/datasets/viber1/indian-law-dataset). "
    "The notebook loads the default available split and selects the first split containing "
    "the data when no explicit train split exists."
)
doc.add_paragraph(
    "Important fields vary by dataset release. The notebook detects an instruction/question/"
    "prompt/input/query field and an answer/response/output/completion/target field, renames "
    "them to `instruction` and `response`, and reports the discovered schema. It also records "
    "sample counts, missing values, duplicate rows, empty text fields, and text-length statistics."
)
for item in [
    "Remove null and whitespace-only instruction/response values.",
    "Normalize Unicode and whitespace.",
    "Normalize curly quotation marks.",
    "Remove exact duplicate instruction-response pairs.",
    "Exclude records above 20,000 characters.",
    "Create a seeded 90% training / 10% validation split.",
]:
    doc.add_paragraph(item, style="List Bullet")

doc.add_heading("C. Instruction Formatting", 1)
doc.add_paragraph(
    "Each cleaned pair is formatted with an explicit system instruction and conversation markers:"
)
p = doc.add_paragraph()
p.add_run("<s>[INST] Question [/INST] Answer </s>").bold = True
doc.add_paragraph(
    "The system text directs the model to distinguish supported legal principles from uncertain "
    "claims and not to invent citations. This format gives the model clear input/output boundaries "
    "and follows an instruction-tuned conversational structure. The notebook then tokenizes the "
    "formatted string and supplies labels for causal language-model training."
)

doc.add_heading("D. Model Setup", 1)
setup_rows = [
    ("Base model", "meta-llama/Llama-3.1-8B-Instruct"),
    ("Quantization", "4-bit NF4, double quantization enabled"),
    ("Compute dtype", "bfloat16 if supported; otherwise float16"),
    ("Tokenizer", "AutoTokenizer for the selected base model"),
    ("Padding", "EOS token used as the pad token; right padding"),
    ("Model loading", "device_map='auto'"),
]
table = doc.add_table(rows=1, cols=2)
table.style = "Table Grid"
table.rows[0].cells[0].text = "Setting"
table.rows[0].cells[1].text = "Value"
for name, value in setup_rows:
    cells = table.add_row().cells
    cells[0].text = name
    cells[1].text = value

doc.add_heading("E. QLoRA Hyperparameters", 1)
hyper_rows = [
    ("Batch size per device", "2"),
    ("Gradient accumulation", "8"),
    ("Effective batch size", "16 when using one GPU"),
    ("Learning rate", "2e-4"),
    ("Epochs", "1 default; increase after pilot validation"),
    ("LoRA rank (r)", "16"),
    ("LoRA alpha", "32"),
    ("LoRA dropout", "0.05"),
    ("LoRA targets", "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"),
    ("Max sequence length", "2,048 tokens"),
    ("Optimizer", "paged_adamw_8bit"),
    ("Scheduler", "Cosine"),
    ("Warmup", "3% of training"),
    ("Weight decay", "0.01"),
    ("Gradient checkpointing", "Enabled"),
]
table = doc.add_table(rows=1, cols=2)
table.style = "Table Grid"
table.rows[0].cells[0].text = "Parameter"
table.rows[0].cells[1].text = "Value"
for name, value in hyper_rows:
    cells = table.add_row().cells
    cells[0].text = name
    cells[1].text = value

doc.add_heading("F. Training Results", 1)
doc.add_paragraph(
    "Record actual measurements here after training. The notebook writes "
    "`training_log.csv`, `loss_curves.png`, `base_vs_finetuned.csv`, "
    "`evaluation_template.csv`, and peak GPU memory to the output folder."
)
for item in [
    "Training loss: populate from Trainer log entries.",
    "Validation loss: populate from eval-loss entries.",
    "Learning-rate schedule: populate from recorded learning-rate values.",
    "GPU memory: compare peak allocated VRAM with/without adapters.",
    "Training duration: record total wall-clock time and per-epoch time.",
]:
    doc.add_paragraph(item, style="List Bullet")

doc.add_heading("G. Generated Legal Responses", 1)
doc.add_paragraph(
    "The notebook asks at least five legal questions: Article 21, the basic-structure doctrine, "
    "habeas corpus versus mandamus, essential contract elements, and negligence liability. "
    "Paste the generated fine-tuned outputs and the exact prompts into this section. Every claim "
    "should then be checked against an official statute, judgment, Constitution of India text, or "
    "another reliable legal source."
)

doc.add_heading("H. Base vs Fine-Tuned Comparison", 1)
comparison = doc.add_table(rows=1, cols=5)
comparison.style = "Table Grid"
headers = ["Question", "Base output", "Fine-tuned output", "Evaluation", "Observed change"]
for i, header in enumerate(headers):
    comparison.rows[0].cells[i].text = header
for _ in range(5):
    row = comparison.add_row().cells
    for i, header in enumerate(headers):
        row[i].text = ""
doc.add_paragraph(
    "Evaluate the base and fine-tuned answers with separate 1–5 ratings for legal relevance, "
    "factual accuracy, completeness, and hallucination control. Identify both improvements and "
    "remaining limitations."
)

doc.add_heading("I. Analysis and Insights", 1)
doc.add_heading("Dataset Quality", 2)
doc.add_paragraph(
    "Discuss the original and cleaned sample counts, balance across legal topics, noisy or "
    "repetitive records, near-template wording, missing fields, and whether instruction formatting "
    "improved consistency. Do not claim balanced coverage without measuring label/topic distribution."
)
doc.add_heading("QLoRA Effectiveness", 2)
doc.add_paragraph(
    "4-bit NF4 quantization reduces model-weight memory and LoRA trains only adapter matrices "
    "instead of all 8 billion parameters. Report the measured VRAM, throughput, and runtime. "
    "Trade-offs include slower backward work, occasional quantization effects, and adapter "
    "quality that may be sensitive to rank and dataset size."
)
doc.add_heading("Legal Domain Adaptation", 2)
doc.add_paragraph(
    "Describe whether terminology and answer structure improved. Typical evidence includes more "
    "consistent use of Article/Section references, better legal organization, and fewer generic "
    "responses. Still verify whether the adapter hallucinated removed citations or used outdated "
    "statutory provisions."
)
doc.add_heading("Parameter-Efficient Fine-Tuning", 2)
doc.add_paragraph(
    "Explain the trainable-parameter count produced by `print_trainable_parameters()` and the "
    "memory-efficiency benefit. PEFT makes iteration practical on limited GPUs, but full-validation "
    "of legal correctness cannot be inferred from training loss alone."
)

doc.add_heading("J. Ethical and Legal Disclaimer", 1)
doc.add_paragraph(
    "This system is for educational and research purposes. It does not provide legal advice and "
    "must not replace a qualified Indian legal professional. Outputs should be verified against "
    "current primary sources; Indian law, amendments, and case law can change."
)

doc.add_heading("Reproducibility Checklist", 1)
for item in [
    "Random seed: 42",
    "Dataset and model revisions: record the snapshot/revision used",
    "Environment and CUDA versions: record before training",
    "Hyperparameter table completed",
    "Loss curves and CSV logs included",
    "Fine-tuned adapter and tokenizer folder preserved",
    "Base/fine-tuned outputs evaluated against reliable sources",
]:
    doc.add_paragraph(item, style="List Bullet")

doc.save(OUT / "Indian_Law_QLoRA_Assignment_Report.docx")

print("Created:")
print(OUT / "Indian_Law_QLoRA_Assignment.ipynb")
print(OUT / "Indian_Law_QLoRA_Assignment_Report.docx")
