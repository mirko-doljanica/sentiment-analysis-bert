# train.py — DistilBERT fine-tuning on IMDb (binary sentiment)
import argparse, json, os, torch
from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, Trainer, TrainingArguments
)
import evaluate
import numpy as np

# ---------------- args ----------------
p = argparse.ArgumentParser()
p.add_argument("--model_name", type=str, default="distilbert-base-uncased")
p.add_argument("--max_length", type=int, default=256)
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--fast", action="store_true", help="use a small subset to smoke-test")
p.add_argument("--outdir", type=str, default="outputs")
p.add_argument("--artifacts", type=str, default="artifacts")
args = p.parse_args()

OUT = Path(args.outdir); OUT.mkdir(exist_ok=True)
ART = Path(args.artifacts); ART.mkdir(exist_ok=True)

# ---------------- data ----------------
ds = load_dataset("imdb")
if args.fast:
    # tiny subsets for quick smoke-test
    ds["train"] = ds["train"].shuffle(seed=42).select(range(2000))
    ds["test"]  = ds["test"].shuffle(seed=42).select(range(1000))

# ---------------- tokenizer ----------------
tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=args.max_length)

ds_enc = ds.map(tokenize, batched=True, remove_columns=["text"])

# ---------------- model ----------------
num_labels = 2
model = AutoModelForSequenceClassification.from_pretrained(
    args.model_name, num_labels=num_labels
)

# ---------------- metrics ----------------
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")
precision = evaluate.load("precision")
recall = evaluate.load("recall")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1.compute(predictions=preds, references=labels, average="weighted")["f1"],
        "precision": precision.compute(predictions=preds, references=labels, average="weighted")["precision"],
        "recall": recall.compute(predictions=preds, references=labels, average="weighted")["recall"],
    }

# ---------------- trainer ----------------
collator = DataCollatorWithPadding(tokenizer=tok)
use_cuda = torch.cuda.is_available()
fp16 = bool(use_cuda)  # only on GPU

train_args = TrainingArguments(
    output_dir=str(OUT),
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_strategy="steps",
    logging_steps=50,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    gradient_accumulation_steps=2 if not use_cuda else 1,
    learning_rate=args.lr,
    weight_decay=0.01,
    warmup_ratio=0.06,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    fp16=fp16,
    report_to="none",   # keep console clean
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=ds_enc["train"],
    eval_dataset=ds_enc["test"],
    tokenizer=tok,
    data_collator=collator,
    compute_metrics=compute_metrics,
)

# ---------------- train & evaluate ----------------
trainer.train()
eval_test = trainer.evaluate(ds_enc["test"])
print("\nFinal test metrics:", eval_test)

# ---------------- save artifacts ----------------
save_dir = ART / "distilbert-imdb"
trainer.save_model(save_dir)
tok.save_pretrained(save_dir)

with open(ART / "meta.json", "w") as f:
    json.dump(
        {
            "model_name": args.model_name,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "batch": args.batch,
            "test_metrics": {k: float(v) for k, v in eval_test.items()},
            "label_mapping": {0: "neg", 1: "pos"},
        },
        f,
        indent=2,
    )

print(f"\nSaved model + tokenizer to: {save_dir}")
print(f"Saved meta to: {ART / 'meta.json'}")