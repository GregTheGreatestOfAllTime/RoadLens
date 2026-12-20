# Stage 6: Retinexformer low-light enhancement

Retinexformer is an optional preprocessing step before the frozen Stage 5
detector ensemble. It is disabled by default. When enabled in
`configs/detectors.json`, only frames classified as dark are enhanced; callers
can explicitly request a one-frame override with
`predict_with_individuals(..., manual_enhancement=True)`. Original-image
inference remains the default, and windshield-glare review remains independent
of low-light enhancement.

The fused result's `enhancement` field records whether enhancement was applied,
the selected checkpoint, preprocessing mode, visibility decision, elapsed
enhancement time, and any fallback error. A failed enhancement emits a warning
and sends the unchanged original input to the detector.

## Architecture and preprocessing

The two selected upstream configurations both specify `RetinexFormer` with
three input/output channels, `n_feat: 40`, `stage: 1`, and
`num_blocks: [1, 2, 2]`. Checkpoint mapping:

| Checkpoint | Matching upstream config | Hugging Face SHA-256 |
|---|---|---|
| `SDSD_outdoor.pth` | `Options/RetinexFormer_SDSD_outdoor.yml` | `19e6685dbc282fcbab83676d131f2f39f75aa14e815a64b29560ea47df18aae2` |
| `NTIRE.pth` | `Options/RetinexFormer_NTIRE.yml` | `ba460a6882090ff3312c11fe96b3e7dc5be8e013b8c3b3a7ef6a529cc5ff27fa` |

Weights were downloaded from Hugging Face revision
`69323474fda0a3448af63935f079570e69b91abb`. The reference implementation was
inspected at Git revision `521b0bc8010cdc967fa920f2e71cc4d2aafb1f30`.
Inference converts BGR input to RGB float32 in `[0, 1]`, pads only the
bottom/right edges to a multiple of four using reflection (replication when
reflection padding is invalid), runs the model, crops the padding, clamps to
`[0, 1]`, and restores the original channel order, dtype/range, and dimensions.
CPU is the default device. Checkpoints are SHA-256-verified and strictly loaded
only on the first frame that actually needs enhancement.

Download either checkpoint from the pinned revision:

```bash
mkdir -p models/retinexformer
curl --fail --location --retry 3 "https://huggingface.co/CaiYuanhao/Retinexformer/resolve/69323474fda0a3448af63935f079570e69b91abb/SDSD_outdoor.pth" \
  -o models/retinexformer/SDSD_outdoor.pth
curl --fail --location --retry 3 "https://huggingface.co/CaiYuanhao/Retinexformer/resolve/69323474fda0a3448af63935f079570e69b91abb/NTIRE.pth" \
  -o models/retinexformer/NTIRE.pth
```

To select the NTIRE checkpoint, change the Retinexformer checkpoint path in
`configs/detectors.json` to `models/retinexformer/NTIRE.pth`; to enable the
visibility-aware step, set `use_retinexformer` to `true`. Enhancement weights
are local ignored files and are not added to Git. No additional Python
dependencies were installed; the attention tensor reshaping avoids the
upstream implementation's `einops` dependency.

## Attribution and licensing

Implementation source: [caiyuanhao1998/Retinexformer](https://github.com/caiyuanhao1998/Retinexformer).
Model weights: [CaiYuanhao/Retinexformer](https://huggingface.co/CaiYuanhao/Retinexformer).
Paper: Cai et al., *Retinexformer: One-stage Retinex-based Transformer for
Low-light Image Enhancement*, ICCV 2023,
[arXiv:2303.06705](https://arxiv.org/abs/2303.06705).

The upstream code repository is MIT-licensed, Copyright (c) 2023 Yuanhao Cai.
The upstream Hugging Face repository does not declare a separate model-weight
license in its model metadata; confirm the applicable terms with the model
authors before redistributing weights.

> MIT License
>
> Copyright (c) 2023 Yuanhao Cai
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Evaluation status

The [MWPD dataset](../data/README.md) was audited and used as a separate,
explicitly night-tagged collection. Its 12 exported variants represent only 7
source frames from two recordings. Recording-level partitioning assigns
`Vid_Ca` to validation (1 frame/box) and `Vid_Pr` to locked evaluation (6
frames/22 boxes). The latter recording's variants span the publisher's valid
and test folders, so this benchmark keeps the entire recording together rather
than trusting those publisher splits. Twilight is not explicitly labelled.
MWPD's Mendeley page says CC BY 4.0, but its embedded Roboflow metadata says
`Private`; see the data notes before redistributing any derived images.

The locked evaluation used the exact frozen Stage 5 ensemble, detector
configuration, and operating confidence thresholds. Results are variant-
weighted and highly exploratory because the locked set is only one recording
and six source frames:

| Input | Precision | Recall | mAP50 | mAP50-95 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.0000 | 0.0000 | 0.0091 | 0.0020 | 0 | 22 |
| SDSD outdoor | 0.0000 | 0.0000 | 0.0041 | 0.0008 | 4 | 22 |
| NTIRE | 0.0000 | 0.0000 | 0.0095 | 0.0026 | 0 | 22 |

No variant produced a true positive at the frozen operating thresholds. AP
uses the benchmark's 0.001 confidence floor, while precision/recall and FP/FN
use the frozen thresholds; the one-frame validation AP is not informative.
NTIRE's tiny mAP change is not evidence of improvement on this sample, and
SDSD added false positives without recovering any boxes. **Neither checkpoint
is selected; original-image inference remains the default.** Do not tune from
these results or treat the repeated Roboflow variants as independent frames.

CPU inference measured 5.093 s/image enhancement for SDSD and 5.211 s/image
for NTIRE (including lazy checkpoint load on the first frame); detection
latency for the full three-model ensemble was 0.468 s/image original, 0.535
s/image SDSD, and 0.433 s/image NTIRE. Peak process RSS for the complete run
was 2,429.7 MiB; CUDA memory was not measured. Detection model loading is not
included in those latency figures. The run used the existing environment
(PyTorch 2.16.0+cu132 and Ultralytics 8.4.246); no dependencies were installed
or upgraded.

The machine-readable audit, partition manifest, predictions, and 12 labelled
comparison panels are in `results/benchmarks/retinexformer/mwpd/`. Reproduce
the run with:

```bash
python -m examples.benchmark_retinexformer_mwpd
```

The consumed Stage 5 test split was not opened or used. The result is too small
to justify selection or a production performance claim.

The downloaded weights and architecture were smoke-tested independently on
three unlabelled low-light examples from the upstream demo repository. This
checks checkpoint compatibility and output shape only; it is not evidence of
improved road-damage detection.
