from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from transformers import PreTrainedModel, PreTrainedTokenizer


from scores import ConditionalScores

log = logging.getLogger("utils")


_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        log.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        log.info("Using MPS")
        return torch.device("mps")
    log.info("Using CPU")
    return torch.device("cpu")


def prepare_hf_model(
    cfg: DictConfig,
    device: torch.device | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a HuggingFace causal LM and its tokenizer.
    Args:
        cfg: Config object with model specifications (see configs/experiment.yaml)
        device: Optional torch device to load the model onto (default: auto-detect best)

    Returns:
        model: The loaded HuggingFace model
        tokenizer: The corresponding HuggingFace tokenizer
    """
    device = device or get_device()
    token = os.environ.get("HF_TOKEN")
    if token is None:
        log.warning(
            "HF_TOKEN not set. This will fail for gated models "
            "(Llama, Gemma, etc.). Set it with: export HF_TOKEN=..."
        )

    dtype_str = cfg.model["dtype"]
    if dtype_str not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype '{dtype_str}'. Choose from {list(_DTYPE_MAP)}"
        )
    dtype = _DTYPE_MAP[dtype_str]

    n_gpus = torch.cuda.device_count()
    if device.type == "cuda" and n_gpus > 1:
        log.info(f"Detected {n_gpus} GPUs. Sharding model with device_map='auto'.")
        device_map: str | dict[str, torch.device] = "auto"
    else:
        device_map = {"": device}

    # Checkpoints whose architecture is not built into transformers (e.g.
    # Phi-3-small) ship their own modelling code on the Hub; opt in per model
    # config with `trust_remote_code: True`. Read with .get so configs without
    # the key, and their recorded config hashes, are unchanged.
    trust_remote_code = bool(cfg.model.get("trust_remote_code", False))

    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model["model"],
            token=token,
            dtype=dtype,
            attn_implementation=cfg.model.get("attn_implementation", "eager"),
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model["model"],
            token=token,
            torch_dtype=dtype,
            attn_implementation=cfg.model.get("attn_implementation", "eager"),
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model["model"], token=token, trust_remote_code=trust_remote_code
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def _scores_from_logprobs(
    log_probs_i: torch.Tensor,
    target_ids: torch.Tensor,
    target_length: int,
    min_lp: float = -500.0,
) -> ConditionalScores:
    """
    Compute ConditionalScores from log probabilities of target token IDs.
    Args:
        log_probs_i (torch.Tensor): Log probabilities for the full input (shape: [T, Vocab]),
            where L is the total sequence length and Vocab is the vocabulary size of the LLM.
        target_ids (torch.Tensor): Token IDs for the target sequence (shape: [L]).
        target_length (int): Length of the target sequence.
        min_lp (float): Minimum log probability to clamp to.

    Returns:
        ConditionalScores: Computed scores for the given input.
    """

    T = log_probs_i.size(0)
    L = target_length
    prefix_len = T - L - 1

    if prefix_len < 0:
        raise ValueError(f"prefix_len={prefix_len} < 0 (T={T}, L={L})")

    lp_slice = log_probs_i[prefix_len : prefix_len + L, :]
    tgt_ids = target_ids[:L].to(lp_slice.device)

    token_lp = lp_slice.gather(1, tgt_ids.unsqueeze(1)).squeeze(1)
    token_lp = torch.nan_to_num(token_lp, nan=min_lp, neginf=min_lp)
    token_lp = token_lp.clamp(min=min_lp, max=0.0)

    perplexity = torch.exp(-token_lp.mean()).item()
    ptp = 1.0 / perplexity
    log_prob = token_lp.sum().item()
    prob = float(np.exp(np.clip(log_prob, min_lp, 0)))

    return ConditionalScores(
        prob=prob,
        log_prob=log_prob,
        perplexity=perplexity,
        ptp=ptp,
        num_tokens=L,
    )


def hash_config(cfg: DictConfig) -> str:
    """Return a short stable hash of the config for use in filenames."""
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    cfg_str = json.dumps(cfg_dict, sort_keys=True)
    return hashlib.md5(cfg_str.encode()).hexdigest()[:8]


