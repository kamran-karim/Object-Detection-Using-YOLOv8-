AI 375 COMPUTER VISION — ASSIGNMENT 2
Small Object Detection Using YOLOv8 — Baseline vs Fine-Tuned

Student: Kamran Karim
Registration: F2023376243
Semester: 7th
Repository: https://github.com/kamran-karim/Object-Detection-Using-YOLOv8-

1. PURPOSE
Compare unchanged COCO-pretrained YOLOv8n with the same architecture fine-tuned
on VisDrone small-object aerial images. All reported results are measured.

2. DATASET AND PREPROCESSING
VisDrone2019-DET: https://github.com/VisDrone/VisDrone-Dataset
Dataset documentation: https://docs.ultralytics.com/datasets/detect/visdrone/
Raw data source used in notebook: Ultralytics assets release v0.0.0.
Official train: 6,471 images; used a deterministic 2,000-image sample.
Official validation: 548 images; used all.
Official test-dev: 1,610 images; used all; no test images used for training.
Seed: 42. Sorted JPG filenames sampled using random.Random(42).
The test split has 68,202 retained ground-truth instances.

The original 80-class COCO indices and detection head were preserved. Six common
classes are supervised/evaluated: person=0, bicycle=1, car=2, motorcycle=3,
bus=5, truck=7. Original VisDrone IDs 1 and 2 both map to person, 3 to
bicycle, 4 to car, 6 to truck, 9 to bus, 10 to motorcycle. Van, tricycle,
awning-tricycle, other classes and regions with annotation score 0 were omitted.
Boxes were clipped to image boundaries, converted from pixel top-left x,y,w,h
to normalized YOLO center x,y,w,h; degenerate boxes were skipped. The same
processed class mapping and test images were used for both models.

3. ENVIRONMENT
Google Colab; Tesla T4 (14,913 MiB reported by PyTorch); CUDA 13.0;
Python 3.13.18; PyTorch 2.14.1+cu130; Ultralytics 8.4.261.
Libraries: ultralytics, torch, numpy, pandas, Pillow, matplotlib, OpenCV,
PyYAML, google.colab and IPython; FFmpeg for MP4 encoding.
The notebook used Colab's preinstalled packages except for ultralytics.
requirements.txt lists core dependencies; exact ancillary package versions
were not recorded. Reproducing the exact numbers may depend on the installed
CUDA/PyTorch/Ultralytics and hardware.

4. REPRODUCE RESULTS
a. Open AI375_Assignment2_Kamran_Karim.ipynb in Google Colab.
b. Use a fresh runtime and select Runtime > Change runtime type > T4 GPU.
c. Execute cells in order. Approve Google Drive mount when prompted.
d. Download raw data, preprocess train/val/test splits, create data.yaml.
e. Evaluate yolov8n.pt on test before fine-tuning, then train from a fresh
   copy of yolov8n.pt using train and validation only.
f. Load Fine_Tuned_YOLOv8n/weights/best.pt and evaluate on the same test split.
g. Generate tables, comparison graph, five image comparisons and confidence
   statistics, detailed fixed-threshold diagnostics, and training loss curves.
h. Run webcam cell in a browser, grant permission and point the camera at
   relevant objects (preferably distant people, bicycles and vehicles).
i. The notebook saves files in /content/drive/MyDrive/AI375_Kamran_Karim.
   data.yaml uses the original Colab dataset path; preprocessing recreates it.
   Existing runs may be overwritten; use a fresh project directory for reruns
   if preserving the original run. No dataset images are bundled in the ZIP.

Training configuration: YOLOv8n, 20 epochs, batch 16, imgsz 640,
AdamW, initial learning rate 0.001, seed 42, deterministic=True, AMP=True,
workers=2, patience=20, max_det=1000, rect=False. Training time 1004.37 s
(about 16.74 minutes). Fine_Tuned_YOLOv8n/args.yaml is the actual saved config.
The selected best.pt is the actual validation-selected checkpoint (6.5 MB).

5. FAIR TEST EVALUATION
Identical settings: imgsz=640; batch=16; six classes above; conf=0.001
for AP curves; NMS IoU=0.7; max_det=1000; rect=False; CUDA device 0.
Ultralytics summary precision and recall are computed at its F1 operating
point; they are distinct from the separately measured fixed-confidence
micro metrics below. Inference FPS = 1000 / reported inference ms per image
in batched GPU validation; not camera FPS or end-to-end speed.
The five visual comparisons use conf=0.25 and the same NMS, model input,
and classes. Three reproducibly random scenes plus the two highest-density
test images were chosen before comparing detections.

Fixed-threshold analysis: predictions matched one-to-one to ground truth
of the same class, descending confidence >=0.25, matching IoU >=0.5.
Small: bounding box area after resizing to 640 (letterbox scale) < 32*32
pixels, a custom input-scale definition, not official COCO small AP.
Crowded: >=51 relevant ground-truth objects, the test-set 75th percentile
(420 images, including ties). Test contains 63,646 small instances.
Omitted categories/ignored regions may contribute apparent false positives.

6. ACTUAL TEST RESULTS
Metric                    Baseline      Fine-tuned
Precision                 0.202783      0.403619
Recall                    0.084223      0.281409
mAP@0.5                   0.061016      0.268843
mAP@0.5:0.95              0.032098      0.147168
Inference ms              3.673808      3.637401
FPS (inference only)      272.197145    274.921561

At fixed confidence 0.25, small-object recall improves from 5.46% to 30.76%;
crowded-scene recall improves from 6.63% to 26.97%. Fixed-threshold precision
decreases from 64.66% to 61.31% and false positives increase from 2,667 to
14,485; the accuracy/sensitivity trade-off is discussed in the report.

7. DELIVERABLES AND FILES
AI375_Assignment2_Kamran_Karim.ipynb  Complete notebook with actual outputs.
data.yaml                            Dataset configuration.
Fine_Tuned_YOLOv8n/args.yaml          Original training configuration.
Fine_Tuned_YOLOv8n/weights/best.pt    Original best checkpoint.
Fine_Tuned_YOLOv8n/results.csv       Actual per-epoch training and validation.
Fine_Tuned_YOLOv8n/results.svg       Original Ultralytics figures.
Training_Loss_Curves.png             Actual training and validation losses.
baseline_results.csv                Baseline test metrics.
fine_tuned_results.csv              Fine-tuned test metrics.
performance_comparison.csv/.png      Comparative table and graph.
Detection_Results/                  Five examples with all three image views.
confidence_comparison.csv            Counts and mean detected confidence.
detailed_detection_analysis.csv     Per-image matching statistics.
small_object_analysis.csv            Full/crowded fixed-threshold summaries.
Baseline_Evaluation/                 Baseline evaluation figures.
Fine_Tuned_Evaluation/               Fine-tuned evaluation figures.
Demo_Video.mp4                       18-second actual webcam output, 640x480,
                                    H.264, 15 fps playback. Overlay is
                                    approximate live capture + inference FPS.
                                    Initial close-up demo shows misclassifications;
                                    replace it with a distant relevant-object
                                    scene before final submission.
Technical_Report.pdf/.docx           Six-page report in final/viewable and editable forms.

The notebook retained original outputs and restored its missing comparison
figures/table from the actual exported files. The loss-curves cell was added
from the recorded training CSV. No experimental results were invented.

8. GITHUB
Repository URL: https://github.com/kamran-karim/Object-Detection-Using-YOLOv8-
Repository created by the student; upload the source notebook, README,
requirements.txt, configuration, and supporting experiment files. For a private
repository, share access with the instructor. The notebook and demo include
webcam imagery; do not publish them publicly without considering privacy.
The repository link in the report identifies the intended submission location,
not a claim that files have already been uploaded.

References:
VisDrone dataset: https://github.com/VisDrone/VisDrone-Dataset
Ultralytics VisDrone guide: https://docs.ultralytics.com/datasets/detect/visdrone/
Ultralytics validation: https://docs.ultralytics.com/modes/val/
