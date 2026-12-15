# AgroGrade AI — Model Comparison

Candidate selection uses validation data only. The user-provided historical baseline test accuracies were fruit 0.6704 and quality 0.8926; they were not recomputed and are reference-only because the current baseline checkpoint hash differs from the initial audit version. The selected candidate's test split was evaluated once.

- Device: `cuda`
- Baseline checkpoint SHA-256: `0f44500d6bd0297d8f9ca1e0569567b1d7c8ef3a5abb0b1c8240c10b9697115c`
- Baseline validation fruit macro-F1: `0.9258`
- Baseline validation quality macro-F1: `0.8760`
- Quality macro-F1 tolerance: `-0.02`
- Selected candidate: `resnet18_light_aug`
- Selection reason: Highest validation fruit macro-F1 among candidates that improve fruit macro-F1 and keep quality macro-F1 within the configured tolerance.

- Cross-split perceptual near-duplicate candidates (Hamming distance <= 4): `88`; treat split metrics cautiously.

### Baseline — validation

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9259 | 0.9281 | 0.9259 | 0.9258 | 0.9258 |
| Quality | 0.8741 | 0.8877 | 0.8741 | 0.8760 | 0.8760 |

Per-class metrics:

**Fruit**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.9070 | 0.8667 | 0.8864 | 45 |
| banana | 0.9783 | 1.0000 | 0.9890 | 45 |
| guava | 0.8571 | 0.9333 | 0.8936 | 45 |
| lime | 0.9524 | 0.8889 | 0.9195 | 45 |
| orange | 0.9756 | 0.8889 | 0.9302 | 45 |
| pomegranate | 0.8980 | 0.9778 | 0.9362 | 45 |

**Quality**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| good | 0.9867 | 0.8222 | 0.8970 | 90 |
| mixed | 0.9080 | 0.8778 | 0.8927 | 90 |
| bad | 0.7685 | 0.9222 | 0.8384 | 90 |

### resnet18_none_aug — validation

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9667 | 0.9673 | 0.9667 | 0.9664 | 0.9664 |
| Quality | 0.9556 | 0.9578 | 0.9556 | 0.9558 | 0.9558 |

Per-class metrics:

**Fruit**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.9778 | 0.9778 | 0.9778 | 45 |
| banana | 1.0000 | 0.9778 | 0.9888 | 45 |
| guava | 0.9375 | 1.0000 | 0.9677 | 45 |
| lime | 0.9756 | 0.8889 | 0.9302 | 45 |
| orange | 0.9348 | 0.9556 | 0.9451 | 45 |
| pomegranate | 0.9783 | 1.0000 | 0.9890 | 45 |

**Quality**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| good | 0.9884 | 0.9444 | 0.9659 | 90 |
| mixed | 0.9082 | 0.9889 | 0.9468 | 90 |
| bad | 0.9767 | 0.9333 | 0.9545 | 90 |

Training time: 376.4 s; parameters: 11,181,129; checkpoint: 42.73 MiB; validation inference: 1.70 ms/image; peak allocated GPU memory: 237.9 MiB.

### resnet18_light_aug — validation

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9667 | 0.9671 | 0.9667 | 0.9667 | 0.9667 |
| Quality | 0.9741 | 0.9759 | 0.9741 | 0.9743 | 0.9743 |

Per-class metrics:

**Fruit**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 1.0000 | 0.9778 | 0.9888 | 45 |
| banana | 1.0000 | 0.9778 | 0.9888 | 45 |
| guava | 0.9773 | 0.9556 | 0.9663 | 45 |
| lime | 0.9111 | 0.9111 | 0.9111 | 45 |
| orange | 0.9362 | 0.9778 | 0.9565 | 45 |
| pomegranate | 0.9783 | 1.0000 | 0.9890 | 45 |

**Quality**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| good | 1.0000 | 0.9667 | 0.9831 | 90 |
| mixed | 0.9278 | 1.0000 | 0.9626 | 90 |
| bad | 1.0000 | 0.9556 | 0.9773 | 90 |

Training time: 293.5 s; parameters: 11,181,129; checkpoint: 42.73 MiB; validation inference: 1.69 ms/image; peak allocated GPU memory: 237.9 MiB.

### Selected ResNet18 — final test (evaluated once)

| Head | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Fruit | 0.9407 | 0.9414 | 0.9407 | 0.9404 | 0.9404 |
| Quality | 0.9556 | 0.9585 | 0.9556 | 0.9558 | 0.9558 |

Per-class metrics:

**Fruit**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.9524 | 0.8889 | 0.9195 | 45 |
| banana | 0.9783 | 1.0000 | 0.9890 | 45 |
| guava | 0.9286 | 0.8667 | 0.8966 | 45 |
| lime | 0.8750 | 0.9333 | 0.9032 | 45 |
| orange | 0.9362 | 0.9778 | 0.9565 | 45 |
| pomegranate | 0.9778 | 0.9778 | 0.9778 | 45 |

**Quality**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| good | 0.9880 | 0.9111 | 0.9480 | 90 |
| mixed | 0.8990 | 0.9889 | 0.9418 | 90 |
| bad | 0.9886 | 0.9667 | 0.9775 | 90 |

Final test inference: 1.71 ms/image.

## Confusion matrices

Validation: `reports/resnet18/<experiment>/fruit_confusion_matrix.png` and `quality_confusion_matrix.png`.
Test: `reports/resnet18/selected_test_fruit_confusion_matrix.png` and `selected_test_quality_confusion_matrix.png`.
