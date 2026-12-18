# zkkkkkqqqqq

最近在用 PyTorch 学大模型微调。先[手写了一个 LoRA 线性层](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/LoRa.py)，看冻结权重后梯度怎么变，又用 BLOOM 做了个中文指令微调实验。

### [LoRA 和 LoRA+ 对照实验](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/lora_plus)

同样的 5,000 条样本，训练一轮。我把 B 矩阵的学习率调到 A 的 16 倍，验证损失从 **2.4323** 降到了 **2.2894**。两次训练都用了 8 分多钟。

[训练代码和实验记录](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/tree/main/lora_plus) · [验证损失曲线](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/validation.svg) · [交互式推理](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/lora_plus/inference.py)

### 之前的练习

- **[MNIST](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/mnist/train_mnist.py)**：用全连接网络识别手写数字，练习了怎么分批训练、怎么算准确率。
- **[Titanic](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/titanic/titanic.py)**：处理了年龄缺失、船票和船舱信息，训练模型预测乘客是否幸存。Kaggle 提交得分是 **77.03%**。
- **[Spaceship Titanic](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/spaceship_titanic/ship.py)**：把船舱拆成甲板、舱号和左右舷，再结合乘客资料和消费记录做预测，生成了 4,277 条提交结果。

还写了一个 [Q、K、V 投影练习](https://github.com/zkkkkkqqqqq/zkkkkkqqqqq/blob/main/transformer/qkv.py)，用来观察张量形状。

### 怎么跑上面这三个分类练习

需要 Python、PyTorch、torchvision、NumPy、pandas 和 scikit-learn。

- MNIST：运行 `python mnist/train_mnist.py`。第一次会把数据下载到 `mnist/data/`。
- Titanic 和 Spaceship Titanic：分别在 [Titanic](https://www.kaggle.com/competitions/titanic/data) 和 [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic/data) 下载 `train.csv` 和 `test.csv`，放到对应脚本旁边。运行 `python titanic/titanic.py` 或 `python spaceship_titanic/ship.py`，预测会保存到各自目录的 `submission.csv`。
