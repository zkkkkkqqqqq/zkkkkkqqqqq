# LoRA+ 复现 · RoBERTa-base 在 MNLI 上的表现

我选了 [LoRA+ 论文](https://arxiv.org/abs/2402.12354) 中的自然语言推断任务做复现。MNLI 给出一段前提和一个假设，需要判断两者是蕴含、矛盾还是中立。我想知道，提高 B 矩阵的学习率后，模型在没见过的文本领域里能否也有提升。

## 两组验证结果

| 方法 | A 初始学习率 | B 初始学习率 | 同领域准确率 | 跨领域准确率 |
|---|---:|---:|---:|---:|
| LoRA | 5e-5 | 5e-5 | 84.42% | 84.42% |
| LoRA+ | 5e-5 | 4e-3 | 86.94% | 86.62% |

在这次实验中，B 的学习率设为 A 的 80 倍后，同领域和跨领域验证集上的准确率分别提高了 **2.52** 和 **2.20** 个百分点。只跑了种子 42，尚未比较多个种子下的波动。

![同领域验证准确率随训练步数的变化](results/accuracy.png)

[结果汇总](results/summary.csv) · [损失曲线](results/loss.png) · [LoRA 记录](results/lora) · [LoRA+ 记录](results/loraplus)

## 实验设置

两组都用 392,702 条训练样本，在注意力层的 query 和 value 上加 LoRA，秩和 alpha 都是 8。最大序列长度为 128，单卡每批 16 条，梯度累积 2 次。训练 5 轮，共 61,360 步。训练中每 1,000 步在同领域验证集上评估，最后再评估两个验证集。

我基于 [LoRA+ 作者的代码](https://github.com/nikhil-ghosh-berkeley/loraplus) 整理了 [训练入口](glue/src/run_glue.py) 和 [优化器](lora_plus.py)，保留了 [MIT 许可](LICENSE)。我写的 [对照脚本](compare_mnli.py) 负责依次启动两组训练，读取日志并生成曲线和汇总表。公开版使用当前 Python 环境和 Hugging Face 模型名。

## 运行

在本目录下，用支持 CUDA 的 PyTorch 环境运行。只查看参数时，执行第一条命令即可。

```bash
python compare_mnli.py
python -m pip install -r requirements.txt
python -c "from datasets import load_dataset; load_dataset('nyu-mll/glue', 'mnli').save_to_disk('glue/data/glue/mnli')"
python compare_mnli.py --train
```

结果保存在 `glue/output/mnli_compare/` 下的时间戳目录。对新训练的完整输出目录可以使用 `python compare_mnli.py --plot-only 目录路径` 重新画图。这里的 [results](results) 只保留了指标、曲线和逐步记录，不含权重和完整的 trainer_state.json。

[继续看中文 Chatbot 应用](../lora_plus)
