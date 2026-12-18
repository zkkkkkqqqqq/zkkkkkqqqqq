import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()

        # 1. 创建原始线性层（不带偏置）
        self.raw = nn.Linear(in_features, out_features, bias=False)

        # 2. 冻结原始线性层的权重
        self.raw.weight.requires_grad = False

        # 3. 创建可训练矩阵 A
        self.raw_A = nn.Linear(r, out_features, bias=False)

        # 4. 创建可训练矩阵 B
        self.raw_B =nn.Linear(in_features, r, bias=False)

        # 5. 初始化 A 和 B
        nn.init.normal_(self.raw_A.weight, mean=0, std=1)
        nn.init.zeros_(self.raw_B.weight)

        # 6. 设置缩放系数
        self.zoom = alpha/r

    def forward(self, x):
        return self.raw(x) + self.zoom*self.raw_A(self.raw_B(x))

model = LoRALinear(768, 512)

x = torch.randn(32, 10, 768)

output = model(x)

loss = output.sum()

loss.backward()

print(model.raw.weight.grad)
print(model.raw_A.weight.grad)
print(model.raw_B.weight.grad)
