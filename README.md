# zkkkkkqqqqq

我从用 PyTorch 写分类模型开始，后来手写了一个 [LoRA 线性层](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/LoRa.py)，想弄清楚冻结原始权重后，梯度怎么传到 A 和 B。接着我做了两组实验，看看给这两个矩阵设置不同的学习率会有什么影响。

## LoRA+ 项目

### 01 · [论文复现｜RoBERTa 在 MNLI 上的自然语言推断](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/mnli)

给模型一段前提和一个假设，让它判断两者是蕴含、矛盾还是中立。我基于论文作者的代码写了对照脚本，固定数据、随机种子和训练轮数，分别跑了 LoRA 和 LoRA+。

| 验证集 | LoRA | LoRA+ | 准确率变化 |
|---|---:|---:|---:|
| 与训练集同领域 | 84.42% | **86.94%** | +2.52 个百分点 |
| 与训练集跨领域 | 84.42% | **86.62%** | +2.20 个百分点 |

[对照脚本](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/mnli/compare_mnli.py) · [准确率曲线](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/mnli/results/accuracy.png) · [实验记录](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/mnli/results)

### 02 · [个人应用｜用 LoRA+ 微调中文 Chatbot](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/lora_plus)

我把 LoRA+ 用到 BLOOM-1b4-zh 上，用中文 Alpaca 数据做指令微调。训练时只计算回答部分的损失，推理时可以切换两组适配器，在命令行里直接提问。

同一批 4,750 条训练样本、250 条验证样本，训练一轮后，LoRA 和 LoRA+ 的验证损失分别为 **2.4323** 和 **2.2894**。实际试问时，模型能完成简单翻译，有时也会重复生成。

[微调代码](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/chatbot_loraplus.py) · [问答示例与验证曲线](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/lora_plus) · [交互推理](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/inference.py)

---

## PyTorch 学习记录


- **[MNIST](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/mnist/train_mnist.py)**：用全连接网络识别手写数字，练习了怎么分批训练、怎么算准确率。
- **[Titanic](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/titanic/titanic.py)**：处理了年龄缺失、船票和船舱信息，训练模型预测乘客是否幸存。Kaggle 提交得分是 **77.03%**。
- **[Spaceship Titanic](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/spaceship_titanic/ship.py)**：把船舱拆成甲板、舱号和左右舷，再结合乘客资料和消费记录做预测，生成了 4,277 条提交结果。

还写了一个 [Q、K、V 投影练习](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/transformer/qkv.py)，用来观察张量形状。

<details>
<summary>运行三个分类练习</summary>

需要 Python、PyTorch、torchvision、NumPy、pandas 和 scikit-learn。

- MNIST：运行 `python mnist/train_mnist.py`。第一次会把数据下载到 `mnist/data/`。
- Titanic 和 Spaceship Titanic：分别在 [Titanic](https://www.kaggle.com/competitions/titanic/data) 和 [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic/data) 下载 `train.csv` 和 `test.csv`，放到对应脚本旁边。运行 `python titanic/titanic.py` 或 `python spaceship_titanic/ship.py`，预测会保存到各自目录的 `submission.csv`。

</details>
