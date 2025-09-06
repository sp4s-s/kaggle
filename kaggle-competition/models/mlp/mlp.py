import torch
import torch.nn as nn
import torch.nn.functional as F

class Mlp(nn.Module):
    def __init__(self, in_n=8, out_n=2, n_layers=2,n_hidden=64):
        super().__init__
        