"""Training curve of the BERT router (loss and validation accuracy per epoch).

  python scripts/plot_training.py
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

history = json.load(open(config.RESULTS_DIR / "intent_eval.json"))["training"]["history"]
epochs = [h["epoch"] for h in history]
best = max(history, key=lambda h: h["val_acc"])["epoch"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Training Loss")
ax1.plot(epochs, [h["val_loss"] for h in history], marker="o", label="Validation Loss")
ax1.set_title("BERT Router: Loss")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy loss")
ax1.set_xticks(epochs); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epochs, [h["val_acc"] for h in history], marker="o", color="green", label="Validation Accuracy")
ax2.axvline(best, color="grey", linestyle="--", label=f"Best epoch ({best}), saved")
ax2.axvline(3, color="red", linestyle=":", label="Course default (3 epochs)")
ax2.set_title("BERT Router: Validation Accuracy")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
ax2.set_xticks(epochs); ax2.set_ylim(0, 1.05); ax2.legend(loc="lower right"); ax2.grid(alpha=0.3)

plt.tight_layout()
out = config.RESULTS_DIR / "router_training_curve.png"
plt.savefig(out, dpi=150)
print("saved", out)
