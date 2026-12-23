#!/usr/bin/env python3
"""The weights released with NeDO (github.com/zhojyu/nedo, checkpoints/*.pt) as ml_run reads them.

    import_weights.py nedo/checkpoints/2026-12-05.pt nedo.pt

Python's torch.save writes the network as an OrderedDict, which LibTorch's reader does not know; the
tensors and their names are the same.
"""
import sys

import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
torch.save({"network": dict(checkpoint["network"].items()), "config": {"network": dict(checkpoint["config"]["network"])}}, sys.argv[2])
