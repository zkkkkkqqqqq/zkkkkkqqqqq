import torch
from torch import nn

x = torch.randn(2, 4, 8)

print(x.shape)
W_Q = nn.Linear(8, 8, bias=False)
W_K = nn.Linear(8, 8, bias=False)
W_V = nn.Linear(8, 8, bias=False)

Q = W_Q(x)
K = W_K(x)
V = W_V(x)

print(Q.shape)
print(K.shape)
print(V.shape)