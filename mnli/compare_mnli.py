"""RoBERTa / MNLI 对照实验。默认预览，只有 --train 才训练。"""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess

from settings import GLUE, OPTIONS, PYTHON

RUNS = {"lora": "LoRA", "loraplus": "LoRA+"}
OUTPUT = GLUE / "output" / "mnli_compare"


def command(name, folder, args):
    # 复用单次实验的模型、批量和优化器配置，仅覆盖训练轮数。
    options = OPTIONS.copy()
    options[options.index("--num_train_epochs") + 1] = str(args.epochs)
    cmd = [str(PYTHON), "src/run_glue.py", *options,
           "--seed", str(args.seed), "--data_seed", str(args.seed),
           "--learning_rate", "5e-5", "--do_train", "--do_eval",
           "--label_names", "labels", "--eval_strategy", "steps",
           "--eval_steps", "1000", "--logging_steps", "50",
           "--save_strategy", "steps", "--save_steps", "1000",
           "--save_total_limit", "2", "--report_to", "tensorboard",
           "--output_dir", str(folder), "--logging_dir", str(folder / "logs")]
    # 不传比例时，LoraPlusTrainer 使用标准 Trainer 优化器。
    if name == "loraplus":
        cmd += ["--loraplus_lr_ratio", "80"]
    return cmd


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(folder):
    state = read(folder / "trainer_state.json")
    final = read(folder / "eval_results.json")
    train = read(folder / "train_results.json")
    rows = {}

    def point(step):
        return rows.setdefault(step, dict(step=step, train_loss=None,
                                          matched_loss=None, matched_accuracy_pct=None))

    for entry in state["log_history"]:
        if "loss" in entry:
            point(entry["step"])["train_loss"] = entry["loss"]
        if "eval_accuracy" in entry:
            point(entry["step"]).update(matched_loss=entry["eval_loss"],
                                        matched_accuracy_pct=100 * entry["eval_accuracy"])
    # Trainer 在最终双验证前保存 state，补齐最后一步，避免重复计点。
    point(state["global_step"]).update(matched_loss=final["eval_loss"],
                                       matched_accuracy_pct=100 * final["eval_accuracy"])
    history = [rows[k] for k in sorted(rows)]
    if not any(row["train_loss"] is not None for row in history):
        raise ValueError(f"缺少训练损失记录 {folder}")
    table(folder / "history.csv", history)
    summary = dict(method=RUNS[folder.name], steps=state["global_step"],
                   train_loss=train["train_loss"], matched_loss=final["eval_loss"],
                   matched_accuracy_pct=100 * final["eval_accuracy"],
                   mismatched_loss=final["eval_loss_mm"],
                   mismatched_accuracy_pct=100 * final["eval_accuracy_mm"],
                   train_seconds=train["train_runtime"])
    return history, summary


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    results = [collect(root / name) for name in RUNS]
    table(root / "summary.csv", [summary for _, summary in results])
    for filename, panels in [
        ("loss.png", [("train_loss", "Training loss"), ("matched_loss", "MNLI matched validation loss")]),
        ("accuracy.png", [("matched_accuracy_pct", "MNLI matched validation accuracy")]),
    ]:
        fig, axes = plt.subplots(1, len(panels), figsize=(12 if len(panels) == 2 else 8, 4.6),
                                 squeeze=False, layout="constrained")
        for ax, (key, title) in zip(axes[0], panels):
            for (history, summary), color, style in zip(results, ["#2357AC", "#C54B19"], ["-", "--"]):
                points = [(r["step"], r[key]) for r in history if r[key] is not None]
                x, y = zip(*points)
                ax.plot(x, y, color=color, ls=style, lw=1.5, label=summary["method"],
                        marker=None if key == "train_loss" else "o", markersize=3)
            if key.endswith("_pct"):
                ax.yaxis.set_major_formatter(PercentFormatter(100))
            ax.set(title=title, xlabel="Optimizer step")
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False)
        fig.savefig(root / filename, dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="依次训练 LoRA 和 LoRA+")
    mode.add_argument("--plot-only", type=Path, help="从已有的实验目录重新绘图")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.plot_only:
        report(args.plot_only)
        return
    if args.epochs < 1:
        parser.error("epochs 必须为正整数")
    print(f"RoBERTa-base / MNLI | {args.epochs} epochs each | seed {args.seed} | batch 16 x 2")
    print("1. LoRA     A=5e-5  B=5e-5")
    print("2. LoRA+    A=5e-5  B=4e-3")
    if not args.train:
        print("Preview only. Use --train to start.")
        return
    for path in (GLUE / "data/glue/mnli/dataset_dict.json",):
        if not path.is_file():
            raise FileNotFoundError(path)
    root = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True)
    commands = {name: command(name, root / name, args) for name in RUNS}
    (root / "commands.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0",
               TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1")
    for name, cmd in commands.items():
        print(f"Starting {RUNS[name]} -> {root / name}", flush=True)
        subprocess.run(cmd, cwd=GLUE, env=env, check=True)
        collect(root / name)
    report(root)
    print(root)


if __name__ == "__main__":
    main()
