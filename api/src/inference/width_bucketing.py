"""Round the decoder's input width up to a bucket, then trim the audio back.

The decoder's shape comes from sum(pred_dur), so nearly every utterance presents
a width no backend has compiled for. On XPU the first call at a novel width costs
~3s of host-side setup against ~0.4s once that width is warm -- a 5-8x penalty
paid on almost every request, since consecutive sentences rarely land on the same
frame count.

Rounding the width up to a multiple of BUCKET collapses hundreds of possible
widths to a handful, so the penalty is paid once per bucket instead of once per
utterance. The padding is replicate (not zeros) to avoid a discontinuity at the
seam, and the extra audio is sliced off the end, so output length is unchanged.

Padding costs up to BUCKET-1 extra frames of decoder work -- single-digit
milliseconds against the seconds it saves.

See docs/xpu-latency.md.
"""

import torch
from loguru import logger
from torch import nn


class BucketedDecoder(nn.Module):
    """Wraps a decoder, padding its input width up to a multiple of `bucket`."""

    def __init__(self, decoder: nn.Module, bucket: int):
        super().__init__()
        self.decoder = decoder
        self.bucket = bucket

    def forward(self, asr, F0_curve, N, s):
        width = asr.shape[-1]
        target = -(-width // self.bucket) * self.bucket
        if target == width:
            return self.decoder(asr, F0_curve, N, s)

        extra = target - width
        # F0/N are sampled at an integer multiple of the asr rate; derive it
        # rather than assuming 2, so a config change cannot silently misalign.
        rate = F0_curve.shape[-1] // width
        out = self.decoder(
            nn.functional.pad(asr, (0, extra), mode="replicate"),
            nn.functional.pad(F0_curve, (0, extra * rate), mode="replicate"),
            nn.functional.pad(N, (0, extra * rate), mode="replicate"),
            s,
        )
        return out[..., : width * (out.shape[-1] // target)]


def apply(model, bucket: int):
    """Install width bucketing on `model`, in place. No-op for bucket <= 1."""
    if bucket <= 1:
        return model
    if isinstance(model.decoder, BucketedDecoder):
        return model
    model.decoder = BucketedDecoder(model.decoder, bucket)
    logger.info(f"Decoder width bucketing enabled (multiples of {bucket})")
    return model
