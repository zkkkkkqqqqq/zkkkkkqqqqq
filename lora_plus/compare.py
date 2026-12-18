# %% Step1 导入相关包
import json
import math
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).resolve().parent

# %% Step2 读取实验结果
results = []
history = {}

for name, folder in [("LoRA", "chatbot_lora"), ("LoRA+", "chatbot_loraplus")]:
    path = root / folder
    with open(path / "trainer_state.json", encoding="utf-8") as f:
        history[name] = pd.DataFrame(json.load(f)["log_history"])

    with open(path / "train_results.json", encoding="utf-8") as f:
        train = json.load(f)

    with open(path / "eval_results.json", encoding="utf-8") as f:
        evaluation = json.load(f)

    results.append({
        "model": name,
        "ratio": train["lr_ratio"],
        "train_loss": train["train_loss"],
        "eval_loss": evaluation["eval_loss"],
        "PPL": math.exp(evaluation["eval_loss"]),
        "train_runtime_s": train["train_runtime"],
        "peak_memory_mb": train["peak_memory_mb"]
    })

results = pd.DataFrame(results)
print(results.to_string(index=False))
results.to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")

# %% Step3 对比训练损失和验证损失
for key, title in [("loss", "Training Loss"), ("eval_loss", "Validation Loss")]:
    plt.figure(figsize=(10, 5))

    for name, df in history.items():
        data = df.dropna(subset=[key])
        plt.plot(data["step"], data[key], label=name)

    plt.xlabel("Steps")
    plt.ylabel(title)
    plt.title("LoRA vs LoRA+ " + title)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(root / (key + ".png"), dpi=150)

plt.show()
