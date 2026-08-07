#!/usr/bin/env python3
import sys
import torch

data = torch.load(sys.argv[1], weights_only=False)
if isinstance(data, list):
    for i, item in enumerate(data):
        print(f"[{i}] shape={item.shape} dtype={item.dtype}")
else:
    print(f"shape={data.shape} dtype={data.dtype}")
