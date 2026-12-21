"""4-bit NormalFloat language-backbone loading and RNG setup used for the numerical models."""
import random
from pathlib import Path
import numpy as np
import torch

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_llama_4bit(base_model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    local_only = Path(base_model_path).is_dir()
    tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=local_only)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    backbone = AutoModelForCausalLM.from_pretrained(
        base_model_path, quantization_config=qcfg, device_map={'': 0}, local_files_only=local_only
    )
    # Non-reentrant checkpointing avoids hook conflicts under 4-bit LoRA.
    backbone = prepare_model_for_kbit_training(
        backbone,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    )
    backbone = get_peft_model(backbone, lcfg)
    backbone.config.use_cache = False
    return backbone, tok
