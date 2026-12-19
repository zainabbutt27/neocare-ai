# NeoCare AI — MobileNetV2 Jaundice Screening Model Report

- **Model:** MobileNetV2, ImageNet pretrained, frozen backbone, global average pooling, dropout 0.2, 1 sigmoid output. Input 224x224.
- **Training:** Adam, Colab GPU, data augmentation: none.
- **Data:** Misbah's split by patient_id: train 1,563 images (521 babies), validation 336 (112), test 336 (112).
- **Threshold:** 0.59, chosen on validation by maximising F1.
- **Test results:** AUC 0.787, recall 0.675, precision 0.612, accuracy 0.738 (always-low baseline 0.652). Confusion matrix [[169, 50], [38, 79]]: 79 of 117 high-risk photos caught, 38 missed, 50 false alarms.
- **Limits:** one hospital, photos include a colour card, the model misses about one third of high-risk cases, so it is a screening aid and not a diagnosis.
