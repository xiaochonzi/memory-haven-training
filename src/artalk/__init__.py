"""Vendored motion-only ARTalk speech-to-FLAME autoregressive inference modules."""

from .models import BitwiseARModel
from .streaming import ARTalkStreamer, CausalSavgolSmoother

__all__ = ["ARTalkStreamer", "BitwiseARModel", "CausalSavgolSmoother"]
