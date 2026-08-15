# XPU latency: where the time goes

Measured on Arrow Lake-P (Intel Graphics, 128 EU), torch 2.8.0+xpu, one
sentence unless stated. Numbers are wall clock, `torch.xpu.synchronize()` between
stages.

## Stage breakdown

Two sentences, ~45 tokens, streamed:

| stage | XPU | CPU |
|---|---|---|
| model forward | 2.09s | 5.57s |
| convert_audio (mp3) | 0.14s | 0.18s |
| convert_audio (wav / pcm) | 0.003s | — |
| g2p | 0.004s | 0.006s |

The forward is 93% of the request. Everything else is noise by comparison.

## Decisions

- **Encoding format is not the bottleneck.** mp3 costs 0.17s against wav's
  0.003s — a 50x ratio, but 3% of a request. The default stays mp3: the web
  player's MSE streaming path requires it. Clients that want the last 0.17s
  should ask for `wav` or `pcm`.
- **Nothing worth moving to the accelerator.** g2p is 4ms and audio
  normalization is ~3ms. Both hypotheses tested and rejected.
- **`USE_TORCH_COMPILE` shipped off.** See below.

## The real variance: novel decoder widths

Twelve near-identical sentences (51–57 phonemes, 3.70–4.08s of audio each) on a
warm process ran 0.7s or 3–6s, 14x apart, reproducibly per sentence. The cause is
the decoder's input width — `sum(pred_dur)`, the frame count — and whether that
exact width has been run before in this process.

| word | time | width | width seen before? |
|---|---|---|---|
| alpha | 7.895 | 156 | |
| bravo | 5.336 | 154 | |
| charlie | 2.963 | 153 | |
| delta | 2.779 | 150 | |
| **echo** | **0.728** | 154 | **yes** |
| foxtrot | 3.956 | 163 | |
| golf | 3.913 | 149 | |
| **hotel** | **0.698** | 154 | **yes** |
| **india** | **0.684** | 156 | **yes** |
| juliet | 5.120 | 158 | |
| kilo | 3.824 | 151 | |
| lima | 3.803 | 148 | |

12 of 12. A second pass over the same twelve words is uniformly 0.66–0.73s.

A novel width costs ~3s of host-side setup; a warm one ~0.4s. Since `pred_dur` is
data-dependent, consecutive sentences almost never share a width, so nearly every
request paid the penalty.

### What it is not

- **Not SYCL JIT.** `SYCL_CACHE_PERSISTENT=1` fills a 913MB cache; the second
  process run is no faster. So the cache is host-side and per-process, which
  points at oneDNN primitive construction rather than kernel binaries.
- **Not submission mode.** `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0` and
  `SYCL_PI_LEVEL_ZERO_BATCH_SIZE=1` both leave it at 8/11 slow.
- **Not queue depth.** A `torch.xpu.synchronize()` after every module forward
  changes nothing (mean 2.74s vs 2.79s).
- **Not allocator growth.** Reserved memory flatlines at 692MB while times swing.
- **Not GPU clocks.** The iGPU ramps to 2000–2250MHz on slow requests too, and
  sits at 0MHz for 4.7s of a 5.7s request. The stall is host-side.
- **Not the iSTFT.** 3ms in isolation at the real shape.

### Two earlier conclusions that were wrong

- "Not shape-keyed kernel caching — a different sentence padded to identical
  phoneme length is still slow." The padding held *phoneme count* fixed, but the
  decoder's shape comes from `sum(pred_dur)`. Phoneme count does not determine
  width. The test could not have shown what it claimed.
- "Not a width cliff — a synthetic sweep of widths 150–175 is flat at 0.36–0.47s."
  The sweep timed each width twice and reported `min()`, so every number was a
  warm second run. It measured the warm cost at every width, which is exactly the
  0.4s floor, and never the novel-width cost.

## The fix: width bucketing

`DECODER_WIDTH_BUCKET` (default 32) rounds the decoder's input width up to a
multiple of 32, then trims the extra audio off the output. Hundreds of possible
widths collapse to a handful of buckets, so the ~3s setup is paid once per bucket
instead of once per utterance. Padding is `replicate`, not zeros, to avoid a
discontinuity at the seam. Set to 1 to disable.

End-to-end through `KokoroV1`, twelve novel utterances:

| | mean | min | max | requests over 1.5s |
|---|---|---|---|---|
| bucketing off | 3.104s | 0.682 | 5.014 | 8 / 11 |
| bucketing on | 1.139s | 0.645 | 5.028 | 1 / 11 |

The one remaining slow request opens a second bucket (width 163 → 192). Cost is
up to 31 extra frames of decoder work, single-digit milliseconds.

Numerically it is a wash, but the control matters: the same input run twice
unpadded already differs by 6.1e-2 (the decoder's noise source is stochastic).
Padded vs unpadded differs by 1.0e-1 — the same order — and the error tracks
signal energy across the whole waveform rather than concentrating at the padded
tail, which is the signature of nondeterminism and not of a seam artifact.

## torch.compile

`torch.compile(dynamic=True)` — dynamic because `pred_dur` decides the decoder's
shape, so every utterance is a distinct shape and static compilation would
recompile per request.

| | novel text | repeat | startup |
|---|---|---|---|
| eager, fresh process | 5.42s | 0.81s | ~7s |
| compiled, fresh process | 2.00s | 0.68s | +188s (cold) / +96s (warm cache) |
| eager, serving process | 2.05s | 0.71s | — |
| compiled, serving process | 2.05s (median) | 0.70s | — |

The inductor cache halves the compile but cannot remove it; Dynamo tracing is
in-process work. Against a process that has already served traffic, eager
catches up and the win disappears. Off by default for that reason.
