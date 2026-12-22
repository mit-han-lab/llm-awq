import sys
import types

import torch

sys.modules.setdefault("awq_inference_engine", types.ModuleType("awq_inference_engine"))

from awq.quantize.auto_clip import auto_clip_layer


def test_auto_clip_layer_accepts_output_width_not_divisible_by_64(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    weight = torch.randn(96, 64)
    inputs = torch.randn(16, 64)
    max_val = auto_clip_layer(
        weight,
        inputs,
        n_bit=4,
        q_config={"zero_point": True, "q_group_size": 64},
        n_sample_token=8,
    )
    assert max_val.shape[0] == 96
