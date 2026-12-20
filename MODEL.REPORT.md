# Model Report: NeoCare AI jaundice screening model

## Model
- MobileNetV2 pretrained on ImageNet, backbone frozen, global average pooling, dropout 0.2, one sigmoid output.
- Output: probability of high risk (bilirubin above 12.9 mg/dL, label `Treatment` = 1).
- Input: 224x224 RGB skin photo, scaled with `mobilenet_v2.preprocess_input`.

## Training
- Data split by baby (`patient_id`): train 1,563 images (521 babies), validation 336 (112), test 336 (112).
- Adam optimiser (learning rate 1e-3), binary cross-entropy, 10 epochs, batch size 32, no class weights.
- Augmentation on training photos: random horizontal flip and small random rotation.
- Trained on a Colab GPU. Python 3.13, TensorFlow 2.21.0, Keras 3.15.1.
- Decision threshold 0.22, chosen on the validation set by maximising F1 (validation AUC 0.704, F1 0.635). The test set was looked at once, at the end.

## Test results (336 images, 117 high risk)
| Metric | Value |
|---|---|
| AUC | 0.778 |
| Recall (high risk) | 0.889 (104 of 117 caught, 13 missed) |
| Precision (high risk) | 0.505 (102 false alarms) |
| Accuracy | 0.658 (always guessing low risk: 0.652) |

Confusion matrix (rows: true low / true high, columns: predicted low / predicted high): [[117, 102], [13, 104]]

## How the app uses it
- A score within 0.04 of the threshold is reported as "unsure". "High" and "unsure" both lead to "see a doctor soon".
- Fixed safety rules decide the urgency, so any danger sign means "see a doctor now" whatever the photo says. A "low" result never rules out jaundice.

## Limits
- One hospital, small dataset (745 babies). Results differ between validation and test, so they are noisy.
- Photos were taken with a colour card, so ordinary phone photos may be less accurate.
- The model favours catching cases, so about half of its high-risk flags are false alarms. It is a screening aid, not a diagnosis.
