"""Tests for decoder width bucketing."""

import torch
from torch import nn

from api.src.inference.width_bucketing import BucketedDecoder, apply

HOP = 600  # decoder output samples per input frame


class FakeDecoder(nn.Module):
    """Records the width it was handed and emits HOP samples per input frame."""

    def __init__(self):
        super().__init__()
        self.seen_widths = []

    def forward(self, asr, F0_curve, N, s):
        width = asr.shape[-1]
        self.seen_widths.append(width)
        # Ramp, so a wrong slice shows up as a wrong value rather than by luck.
        return torch.arange(width * HOP, dtype=torch.float32).unsqueeze(0)


class FakeModel:
    def __init__(self):
        self.decoder = FakeDecoder()


def _inputs(width, rate=2):
    return (
        torch.zeros(1, 512, width),
        torch.zeros(1, width * rate),
        torch.zeros(1, width * rate),
        torch.zeros(1, 128),
    )


def test_width_is_rounded_up_to_the_bucket():
    decoder = FakeDecoder()
    BucketedDecoder(decoder, 32)(*_inputs(150))
    assert decoder.seen_widths == [160]


def test_output_is_trimmed_back_to_the_original_length():
    out = BucketedDecoder(FakeDecoder(), 32)(*_inputs(150))
    assert out.shape[-1] == 150 * HOP


def test_trim_keeps_the_leading_samples():
    padded = BucketedDecoder(FakeDecoder(), 32)(*_inputs(150))
    unpadded = FakeDecoder()(*_inputs(150))
    assert torch.equal(padded, unpadded)


def test_exact_multiple_is_passed_through_untouched():
    decoder = FakeDecoder()
    out = BucketedDecoder(decoder, 32)(*_inputs(160))
    assert decoder.seen_widths == [160]
    assert out.shape[-1] == 160 * HOP


def test_distinct_widths_collapse_to_one_bucket():
    decoder = FakeDecoder()
    bucketed = BucketedDecoder(decoder, 32)
    for width in (129, 140, 155, 160):
        bucketed(*_inputs(width))
    assert set(decoder.seen_widths) == {160}


def test_f0_rate_is_derived_not_assumed():
    """A decoder whose F0/N run at 4x the asr rate must still line up."""

    class RateCheckingDecoder(FakeDecoder):
        def forward(self, asr, F0_curve, N, s):
            assert F0_curve.shape[-1] == asr.shape[-1] * 4
            assert N.shape[-1] == asr.shape[-1] * 4
            return super().forward(asr, F0_curve, N, s)

    out = BucketedDecoder(RateCheckingDecoder(), 32)(*_inputs(150, rate=4))
    assert out.shape[-1] == 150 * HOP


def test_apply_is_a_noop_when_disabled():
    model = FakeModel()
    original = model.decoder
    apply(model, 1)
    assert model.decoder is original


def test_apply_is_idempotent():
    model = FakeModel()
    apply(model, 32)
    wrapper = model.decoder
    apply(model, 32)
    assert model.decoder is wrapper
    assert isinstance(wrapper, BucketedDecoder)


def test_bucketing_is_on_by_default():
    from api.src.core.config import Settings

    assert Settings().decoder_width_bucket == 32
