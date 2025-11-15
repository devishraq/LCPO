"""
Implemented according to https://arxiv.org/pdf/2508.10164
This implementation includes batch processing, padding masks & better numeric stability
"""


import torch as T
import torch.nn as nn
import torch.nn.functional as F


class LCPO(nn.Module):
    def __init__(self,
                 lambda_: float = 0.3,
                 eps: float = 1e-8):

        super(LCPO, self).__init__()
        self.lambda_ = lambda_
        self.eps = eps

    def probs(self,
              x: T.Tensor,
              y: T.Tensor,
              attn_mask: T.Tensor) -> T.Tensor:

        log_probs = F.log_softmax(x, dim=-1)
        token_log_probs = T.gather(log_probs, 2, y.unsqueeze(2)).squeeze(2)
        masked_log_probs = token_log_probs * attn_mask

        sum_log_probs = T.sum(masked_log_probs, dim=-1)
        sequence_lengths = T.sum(attn_mask, dim=-1)

        return sum_log_probs / (sequence_lengths + self.eps)


    def forward(self,
                logits_w: T.Tensor,
                labels_w: T.Tensor,
                attn_mask_w: T.Tensor,

                logits_l: T.Tensor,
                labels_l: T.Tensor,
                attn_mask_l: T.Tensor) -> T.Tensor:

        log_probs_w = self.probs(logits_w, labels_w, attn_mask_w)
        log_probs_l = self.probs(logits_l, labels_l, attn_mask_l)

        probs_w = T.exp(log_probs_w)
        probs_l = T.exp(log_probs_l)

        r_w = T.log((probs_w + self.eps) / (1 - probs_w + self.eps))
        r_l = T.log((probs_l + self.eps) / (1 - probs_l + self.eps))
        r_diff = r_w - r_l

        # L = -λ * log(σ(reward_diff)) -> λ * softplus(-reward_diff)
        loss = self.lambda_ * F.softplus(-r_diff)

        return loss.mean()

