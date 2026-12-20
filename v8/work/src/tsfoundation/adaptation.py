"""Save or restore the trainable state. Supply only compatible local checkpoints."""
from pathlib import Path
from typing import Dict, Union
import torch
import torch.nn as nn

def save_trainable_state(model: nn.Module, path: Union[str, Path]) -> None:
    state = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(state, path)


def load_trainable_state(model: nn.Module, state_or_path: Union[str, Path, Dict[str, torch.Tensor]]) -> None:
    if isinstance(state_or_path, (str, Path)):
        state = torch.load(state_or_path, map_location='cpu', weights_only=True)
    else:
        state = state_or_path
    expected = {k for k,v in model.named_parameters() if v.requires_grad}
    if set(state) != expected:
        raise ValueError(f'Checkpoint key mismatch: {len(expected-set(state))} missing, {len(set(state)-expected)} extra')
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name].to(param.device, dtype=param.dtype))
