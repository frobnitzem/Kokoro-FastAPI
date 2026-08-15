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

## The real variance

Twelve near-identical sentences (51–57 phonemes, 3.70–4.08s of audio each) on a
warm process:

| | decoder time |
|---|---|
| fast (3 of 12) | 0.37–0.40s |
| slow (9 of 12) | 2.3–5.5s |

Same input size, same output size, 14x apart. Reproducible: the same sentences
land fast or slow across runs.

Ruled out, each by direct measurement:

- **Not shape-keyed kernel caching.** A different sentence padded to an
  identical phoneme length is still slow.
- **Not SYCL JIT.** `SYCL_CACHE_PERSISTENT=1` fills a 913MB cache; the second
  process run is no faster.
- **Not allocator growth.** Reserved memory flatlines at 692MB while times keep
  swinging.
- **Not GPU clocks.** The iGPU ramps to 2000–2250MHz on slow requests too — and
  sits at 0MHz for 4.7s of a 5.7s request, so the stall is host-side.
- **Not the iSTFT.** 3ms in isolation at the real shape.
- **Not a width cliff in the decoder.** Sweeping widths 150–175 with synthetic
  input gives a flat 0.36–0.47s.

Localized to the decoder's conv stack, mechanism unresolved. The flat synthetic
sweep says 0.37s is the achievable cost, so there is roughly a 5x win available
here for whoever finds it.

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
