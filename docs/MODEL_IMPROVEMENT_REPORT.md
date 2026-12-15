# AgroGrade AI Model Improvement Report

## Summary

A pretrained two-head ResNet18 with conservative training-only augmentation was selected
using validation macro-F1. It is now the FastAPI default at
`models/resnet18_best.pth`. The legacy CNN remains available as
`models/best_model.pth` and can still be selected explicitly. The dataset, split CSVs,
and legacy checkpoint were not intentionally changed by the training or evaluation code.

The selected candidate improved validation fruit macro-F1 from 0.9258 to 0.9667 and
quality macro-F1 from 0.8760 to 0.9743. Its one-time test result was fruit accuracy
94.07% / macro-F1 0.9404 and quality accuracy 95.56% / macro-F1 0.9558.
Interpret these estimates cautiously: the split audit found cross-split near-duplicate
image candidates.

## Baseline and error analysis

The original user-provided historical test reference was fruit accuracy 67.04%, quality
accuracy 89.26%, and recall of 40% for Apple, 36% for Guava, and 62% for Lime. Those
figures are retained as historical reference only.

During this task, the working `models/best_model.pth` SHA-256 changed from
`8197AAE6748C8118A79505197830F9A994D6726D4EB3336C63BFDD6B40F939D7` to
`0F44500D6BD0297D8F9CA1E0569567B1D7C8EF3A5ABB0B1C8240C10B9697115C`. The source of
that change could not be established. The user confirmed the current checkpoint was
intended, and all final baseline validation comparisons below use that stable current
hash. The older intermediate validation report is superseded. No baseline test evaluation
was repeated.

Current-checkpoint validation results (270 images):

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9259 | 0.9281 | 0.9259 | 0.9258 | 0.9258 |
| Quality | 0.8741 | 0.8877 | 0.8741 | 0.8760 | 0.8760 |

Error review found:

- Apple: recall 0.8667; five validation apples were predicted as pomegranate and one
  as orange.
- Guava: recall 0.9333; the three errors were predicted as apple, banana, and lime.
- Lime: recall 0.8889; five lime images were predicted as guava. Two non-lime images
  were predicted as lime (one guava and one orange).
- Quality errors were concentrated in Good-to-Bad (14) and Mixed-to-Bad (11)
  confusions.

The audit found balanced class combinations: 70 training, 15 validation, and 15 test
images for each fruit-quality pair. It found no missing files, folder/manifest fruit
mismatches, path overlaps, or exact cross-split duplicate content. It did find 88
cross-split perceptual-hash candidates at Hamming distance <= 4; reviewed examples
include near-identical frames from capture sequences. This suggests possible group
leakage and can inflate validation/test performance. Split CSVs were not edited.
Some mixed-quality images also appear to contain multiple fruits, making the single-fruit
label scope ambiguous. They were flagged for manual review only; no labels were changed.

For the original CNN, dataset and FastAPI preprocessing were pixel-equivalent on
validation images: EXIF correction, RGB, aspect-preserving 256 x 256 LANCZOS resize,
centered black padding, float32, and division by 255.

## ResNet18 architecture and training

- Shared pretrained torchvision ResNet18 backbone; the original `fc` is replaced by
  identity pooling.
- Independent fruit head (512 -> 6) and quality head (512 -> 3); forward returns
  `(fruit_logits, quality_logits)`.
- Independent cross-entropy losses are summed.
- Training began with the backbone frozen, then fine-tuned `layer4`.
- Fixed seed 42, batch size 16, four head-training epochs plus eight fine-tuning epochs.
- CUDA mixed precision was enabled on the NVIDIA GeForce GTX 1650 (4 GB).
- Image input preserves the original 256 x 256 LANCZOS aspect-ratio/black-padding
  policy. ResNet inputs are normalized with ImageNet mean `(0.485, 0.456, 0.406)` and
  standard deviation `(0.229, 0.224, 0.225)`.
- Augmentation was applied only during training: horizontal flip p=0.5, rotation +/-10
  degrees, brightness/contrast 0.15, saturation 0.10, hue 0, and no crop.
- Validation and inference are deterministic and have no augmentation.

Both unaugmented and light-augmentation candidates were trained:

| Candidate | Training time | Validation fruit macro-F1 | Validation quality macro-F1 |
|---|---:|---:|---:|
| ResNet18, no augmentation | 376.4 s | 0.9664 | 0.9558 |
| ResNet18, light augmentation | 293.5 s | **0.9667** | **0.9743** |

Light augmentation was selected by validation fruit macro-F1, with quality macro-F1
also improved. The model has 11,181,129 parameters. Recorded peak allocated GPU memory
was 249,423,360 bytes (about 238 MiB); this is allocated memory, not total GPU usage.
The checkpoint is 44,804,017 bytes (42.73 MiB). Median validation inference latency
was about 1.70 ms/image on the training GPU.

## Evaluation

All model selection used validation data only. The validation comparison is in
[`reports/model_comparison.md`](../reports/model_comparison.md), with classification
reports and confusion matrices under `reports/baseline/` and `reports/resnet18/`.

Selected light-augmentation validation results:

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9667 | 0.9671 | 0.9667 | 0.9667 | 0.9667 |
| Quality | 0.9741 | 0.9759 | 0.9741 | 0.9743 | 0.9743 |

The selected candidate was evaluated on the test split once after validation-based
selection. Those stored results were preserved when the baseline validation comparison
was corrected; test inference was not repeated:

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9407 | 0.9414 | 0.9407 | 0.9404 | 0.9404 |
| Quality | 0.9556 | 0.9585 | 0.9556 | 0.9558 | 0.9558 |

Test fruit recall was Apple 0.8889, Banana 1.0000, Guava 0.8667, Lime 0.9333,
Orange 0.9778, and Pomegranate 0.9778. The historical baseline test reference is not
a recomputed paired comparison for the current baseline checkpoint. MobileNetV3 was not
evaluated.

## FastAPI integration

FastAPI defaults to `MODEL_ARCHITECTURE=resnet18` and
`MODEL_CHECKPOINT_PATH=models/resnet18_best.pth`; the original CNN is selectable with
`MODEL_ARCHITECTURE=cnn` and `MODEL_CHECKPOINT_PATH=models/best_model.pth`. Both heads,
the existing response contract, and CUDA-to-CPU fallback are retained. The API applies
ImageNet normalization after the shared image resize/padding preprocessing. Training and
inference use the same mean/std values.

Backend tests passed, including ResNet checkpoint loading on CPU, explicit legacy CNN
loading, an assertion of the ResNet normalization values, and API predictions for real
validation images from all six fruit categories. The already-running FastAPI service
reported CUDA and returned successful predictions. For all six images, the live API
probabilities matched direct inference through the selected checkpoint (maximum
probability delta 0.00000000).

## Limitations and follow-up

- The dataset is small (1,800 images) and contains near-duplicate candidates across
  splits. Reported generalization may be optimistic; a future approved dataset revision
  should group source capture sessions before splitting. Existing split CSVs were left
  untouched.
- Mixed-quality image semantics may conflict with the single-fruit target. Human review
  is needed before any relabeling.
- Baseline checkpoint history changed during the task; the hash recorded above identifies
  the current baseline used for validation. The user-supplied historical test metrics
  remain reference-only.
- Softmax scores are not calibrated quality-certification probabilities. Predictions
  remain advisory.
