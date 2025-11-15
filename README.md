# LCPO

A PyTorch implementation of Logit Contrastive Preference Optimization based on [arxiv:2508.10164](https://arxiv.org/pdf/2508.10164).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from src.lcpo import LCPO

# Initialize
lcpo = LCPO()

# Compute loss
loss = lcpo(logits_w, labels_w, attn_mask_w, logits_l, labels_l, attn_mask_l)
```