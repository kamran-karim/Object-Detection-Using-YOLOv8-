# Small Object Detection Using YOLOv8
AI 375 Computer Vision — Assignment 2

**Kamran Karim** · F2023376243 · 7th Semester

## Experiment

The same COCO-pretrained YOLOv8n architecture was evaluated before and after fine-tuning on a reproducible VisDrone training subset. The full held-out test-dev set was used for both tests.

| Test metric | Baseline | Fine-tuned |
|---|---:|---:|
| Precision | 20.28% | 40.36% |
| Recall | 8.42% | 28.14% |
| mAP@0.5 | 6.10% | 26.88% |
| mAP@0.5:0.95 | 3.21% | 14.72% |
| Inference time | 3.67 ms | 3.64 ms |
| GPU inference FPS | 272.20 | 274.92 |

![Performance comparison](performance_comparison.png)

Small-object recall at confidence 0.25 and matching IoU 0.5 increased from 5.46% to 30.76%. The fine-tuned model also produced more false positives at the fixed threshold. Six shared classes were evaluated; the dataset and threshold caveats are discussed in the report.

## Reproduce

1. Open [the notebook](AI375_Assignment2_Kamran_Karim.ipynb) in Google Colab, choose a T4 GPU runtime, and run cells in order.
2. Mount Drive, download VisDrone, convert labels and sample 2,000 training images with seed 42.
3. Evaluate the baseline, train for 20 epochs (640 input, batch 16, AdamW, initial LR 0.001), select the validation checkpoint, and evaluate the fine-tuned model on the identical test split.
4. Generate comparisons, loss curves, small-object and crowded-scene diagnostics.
5. For the webcam demo, grant browser camera permission, capture a relevant scene, and record the live detection output. The original close-up demo has incorrect classifications and should be improved before submission.

The original experiment used Python 3.13.18, Ultralytics 8.4.261, PyTorch 2.14.1+cu130 and a Tesla T4 GPU. See [README.txt](README.txt) for full reproduction details, label mapping, evaluation definitions, requirements, and file inventory.

## Files

- [Technical report](Technical_Report.pdf)
- [Complete notebook](AI375_Assignment2_Kamran_Karim.ipynb)
- [Training configuration](Fine_Tuned_YOLOv8n/args.yaml) and best checkpoint under Fine_Tuned_YOLOv8n/weights/
- [Training/validation curves](Training_Loss_Curves.png)
- [Five image comparisons](Detection_Results/)
- [Performance results](performance_comparison.csv)
- [Fixed-threshold analysis](small_object_analysis.csv)
- [Confidence scores](confidence_comparison.csv)

Dataset: [VisDrone](https://github.com/VisDrone/VisDrone-Dataset). This repository contains derived results and code, not the full dataset.

Privacy: the notebook and demo contain webcam output. Keep the repository private or remove personal footage before a public release; share the required files with the instructor through the authorized submission channel.
