"""Fine-tuned BERT intent classifier (the learned router)."""
import csv
import random
import time

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config


def set_seed(seed=config.SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def read_csv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows = [r for r in rows if r["text"] and not r["text"].startswith("#")]
    return [r["text"] for r in rows], [r["label"] for r in rows]


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, label2id, max_len):
        self.texts, self.labels, self.tok, self.l2i, self.max_len = texts, labels, tokenizer, label2id, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0), "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.l2i[self.labels[i]], dtype=torch.long)}


def train(epochs=None, lr=None, batch_size=None, max_len=None, freeze_layers=None, base_model=None,
          out_dir=None, verbose=True):
    epochs = epochs or config.INTENT_EPOCHS
    lr = lr or config.INTENT_LR
    batch_size = batch_size or config.INTENT_BATCH_SIZE
    max_len = max_len or config.INTENT_MAX_LEN
    freeze_layers = config.INTENT_FREEZE_LAYERS if freeze_layers is None else freeze_layers
    base_model = base_model or config.INTENT_BASE_MODEL
    out_dir = out_dir or (config.MODELS_DIR / "intent_bert")
    set_seed()
    labels = config.INTENT_LABELS
    l2i = {l: i for i, l in enumerate(labels)}
    Xtr, ytr = read_csv(config.DATA / "intent" / "intent_train.csv")
    Xva, yva = read_csv(config.DATA / "intent" / "intent_val.csv")

    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i)
    if freeze_layers:
        for p in model.base_model.embeddings.parameters():
            p.requires_grad = False
        for layer in model.base_model.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    device = torch.device("cpu")
    model.to(device)

    tr_loader = DataLoader(TextDataset(Xtr, ytr, tok, l2i, max_len), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TextDataset(Xva, yva, tok, l2i, max_len), batch_size=32)
    optim = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=config.INTENT_WEIGHT_DECAY)
    steps = epochs * len(tr_loader)
    sched = get_linear_schedule_with_warmup(optim, int(config.INTENT_WARMUP_RATIO * steps), steps)

    history, best_acc = [], -1
    t0 = time.time()
    for ep in range(epochs):
        model.train(); total = 0.0
        for batch in tr_loader:
            optim.zero_grad()
            out = model(**{k: v.to(device) for k, v in batch.items()})
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); sched.step()
            total += out.loss.item()
        va_acc, va_loss = _evaluate(model, va_loader, device)
        history.append({"epoch": ep + 1, "train_loss": total / len(tr_loader), "val_loss": va_loss, "val_acc": va_acc})
        if verbose:
            print(f"epoch {ep + 1}/{epochs} train_loss={total / len(tr_loader):.4f} val_loss={va_loss:.4f} val_acc={va_acc:.3f}")
        if va_acc > best_acc:                       # keep the best epoch
            best_acc = va_acc
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return {"history": history, "best_val_acc": best_acc, "train_seconds": time.time() - t0,
            "params": {"epochs": epochs, "lr": lr, "batch_size": batch_size, "max_len": max_len,
                       "freeze_layers": freeze_layers, "base_model": base_model,
                       "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}}


@torch.no_grad()
def _evaluate(model, loader, device):
    model.eval(); correct = n = 0; loss = 0.0
    for batch in loader:
        out = model(**{k: v.to(device) for k, v in batch.items()})
        loss += out.loss.item() * len(batch["labels"])
        correct += (out.logits.argmax(-1).cpu() == batch["labels"]).sum().item(); n += len(batch["labels"])
    return correct / n, loss / n


class BertRouter:
    """Same interface as RuleRouter: predict(query) -> intent label."""
    name = "bert"

    def __init__(self, path=None):
        path = path or (config.MODELS_DIR / "intent_bert")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    @torch.no_grad()
    def predict_proba(self, query):
        enc = self.tok(query, truncation=True, max_length=config.INTENT_MAX_LEN, return_tensors="pt")
        p = torch.softmax(self.model(**enc).logits, -1)[0].numpy()
        return {self.model.config.id2label[i]: float(v) for i, v in enumerate(p)}

    def predict(self, query):
        p = self.predict_proba(query)
        return max(p, key=p.get)
