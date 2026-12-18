# 中文 Chatbot · 用 LoRA+ 微调 BLOOM-1b4-zh

我把 [MNLI 分类实验](../mnli) 中分开设置 A、B 学习率的做法用到了中文对话生成上。这里用 PEFT 训练适配器，再用 [推理脚本](inference.py) 加载到基础模型上。每次提问独立处理，不保留前面的对话。

## 本地问答示例

以下是 LoRA+ 适配器的实际输出，使用贪心解码，每次最多生成 128 个 token。

> **我**　你好
>
> **Chatbot**　我是一个智能助手，可以回答您的问题。

> **我**　将以下英文翻译成中文：I love reading books.
>
> **Chatbot**　我非常喜欢阅读书籍。

试问“请列举三种常见的水果。”时，模型列出了苹果、梨和香蕉，随后又开始介绍苹果，重复了几次相同的句子。验证损失能衡量模型对参考回答的预测效果，回答是否简洁、是否遵循指令还需要单独评估。

## LoRA 和 LoRA+ 对照实验

用 [BLOOM-1b4-zh](https://huggingface.co/Langboat/bloom-1b4-zh) 跑了两次。两份脚本都用 PEFT 的 LoRA+ 优化器和 AdamW，只改了学习率比例。A 的初始学习率是 5e-5，B 分别是 5e-5 和 8e-4。

| 方法 | B/A | 验证损失 | 困惑度 | 训练耗时 |
|---|---:|---:|---:|---:|
| [LoRA](chatbot_lora.py) | 1 | 2.4323 | 11.39 | 518 秒 |
| [LoRA+](chatbot_loraplus.py) | 16 | 2.2894 | 9.87 | 510 秒 |

![两组实验在各验证步骤的损失](validation.svg)

第 100 步时，两组的验证损失相差约 0.33，到第 594 步时缩小到 0.14。两组的峰值显存分配量都是 2,897 MiB。这里只跑了一个随机种子，没做回答质量的人评。

## 查看结果

在本目录运行 `python compare.py`，只需要 pandas 和 matplotlib。仓库里保留了两组指标和绘图用的步数、损失记录，可以直接生成训练曲线、验证曲线和 [汇总表](comparison.csv)。重新训练会覆盖对应目录中的记录。

## 重新训练

1. 准备 CUDA 版 PyTorch，运行 `python check_cuda.py` 检查环境。本地环境为 PyTorch 2.9.1+cu128、transformers 4.57.3、peft 0.18.1、datasets 4.4.1、accelerate 1.12.0。
2. 把中文 Alpaca 数据放到 `data/alpaca_data_zh/`。脚本读取 Hugging Face Dataset 的 `save_to_disk` 格式，需要 instruction、input、output 三列。数据版本和顺序会影响抽样结果。
3. 依次运行 `python chatbot_lora.py` 和 `python chatbot_loraplus.py`，再运行 `python compare.py`。
4. 运行 `python inference.py` 试问几句。默认加载 LoRA+，把脚本里的 `lr_ratio` 改为 1 可切换到 LoRA。仓库没有附带权重，需要先训练。

训练脚本沿用了 HuggingFaces_chunvzuo 教程中 PEFT 章节的指令处理方式。序列最多保留 256 个 token，提示词标签设为 -100。去掉截断后没有回答的样本，再用种子 42 打乱，取 4,750 条训练、250 条验证。每次处理 1 条，累积 8 次梯度再更新。只在名称匹配 `.*2.*query_key_value` 的模块上添加适配器。

[手写线性层](LoRa.py) 是单独的梯度练习，训练脚本使用 PEFT 的实现。
