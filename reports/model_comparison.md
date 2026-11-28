# Bird vs Drone: Model Comparison

## Data and validation

The supplied classification dataset contains 3,319 images (2,662 train, 442 validation, 215 test). The detection dataset contains 3,400 images, including 81 background images with empty annotations. All 3,319 classification images match detection images byte for byte and have matching class labels. Image and label integrity checks passed, and no source-image name group crosses splits.

The test set has 121 Bird and 94 Drone images. Predicting Bird for every test image would yield 56.3% accuracy; this is a simple majority-class reference, not a trained baseline.

The classification models resize images to 224 × 224. Training images receive random flips, rotations, crops, and brightness/contrast changes. Validation and test images receive deterministic transforms. MobileNetV3 Small also uses ImageNet normalization because it starts with pretrained weights. The custom CNN uses pixel values in [0, 1].

## Classification results

Model selection used validation drone F1, with validation loss as a tie breaker. The test set was checked only after selection.

| Model | Best epoch | Validation drone F1 | Test accuracy | Test − validation accuracy | Test drone precision | Test drone recall | Test drone F1 | Test macro F1 | Training time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom_cnn | 9 | 82.2% | 85.6% | +3.5 pp | 88.0% | 77.7% | 82.5% | 85.1% | 6.0 min |
| mobilenet_v3_small | 2 | 97.8% | 97.7% | -0.1 pp | 96.8% | 97.9% | 97.4% | 97.6% | 2.0 min |

**Selected for Streamlit:** `mobilenet_v3_small`. Its 95% Wilson interval for test accuracy is 94.7%–99.0% across 215 images; this interval reflects test sample size only.

### Per-class test classification report

| Model | Class | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| custom_cnn | Bird | 121 | 84.1% | 91.7% | 87.7% |
| custom_cnn | Drone | 94 | 88.0% | 77.7% | 82.5% |
| mobilenet_v3_small | Bird | 121 | 98.3% | 97.5% | 97.9% |
| mobilenet_v3_small | Drone | 94 | 96.8% | 97.9% | 97.4% |

### Confusion matrices

Rows are actual Bird, Drone; columns are predicted Bird, Drone.

- `custom_cnn`: `[[111, 10], [21, 73]]`
- Learning curves: [custom_cnn](./custom_cnn_learning_curves.png)
- Confusion matrix plot: [custom_cnn](./custom_cnn_confusion_matrix.png)
- `mobilenet_v3_small`: `[[118, 3], [2, 92]]`
- Learning curves: [mobilenet_v3_small](./mobilenet_v3_small_learning_curves.png)
- Confusion matrix plot: [mobilenet_v3_small](./mobilenet_v3_small_confusion_matrix.png)

## Detection results

YOLOv8n test precision: 81.9%; recall: 77.0%; mAP@50: 81.8%; mAP@50:95: 51.5%.

| Class | Precision | Recall | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: |
| Bird | 78.9% | 65.5% | 73.3% | 45.1% |
| drone | 84.9% | 88.5% | 90.2% | 57.9% |

## Practical limits

The test set is small (215 classification images), and the images originate from a curated Roboflow dataset. Sample images include ordinary ground-level scenes, so the measured score does not establish performance on aerial surveillance footage. Results on live airport, wildlife, or security footage may differ. The classifier assigns one label to a whole image; it cannot locate objects or say that neither class is present. Streamlit confidence is an uncalibrated model probability. Independent real-world validation and threshold calibration are needed before operational use.

The assignment brief lists 3,319 detection images, whereas the supplied detection archive has 3,400. The additional 81 are background images with empty annotation files. This report uses the supplied archive as the source of truth.
