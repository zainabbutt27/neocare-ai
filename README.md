# neocare-ai
AI-assisted screening for newborn jaundice with guidance in Urdu and English.
## Data & Splits
- **Source:** NeoJaundice dataset (Xuzhou Central Hospital; 745 babies, 2,235 images; CC0 licence; Figshare DOI: `10.6084/m9.figshare.22302559`).
- **Label:** `Treatment` (1 = high risk, 0 = low risk), which matches the rule blood > 12.9 mg/dL. 1,302 images are low risk and 933 are high risk.
- **Leakage prevention:** split by `patient_id` into `train.csv`, `val.csv` and `test.csv` (70/15/15), so all 3 photos of a newborn stay in one split. 0 patient overlap. `blood(mg/dL)` and `Treatment` are never used as model inputs.
- **Storage:** raw images are not on GitHub. The small split CSVs (image names and labels only) are in `splits_output/`.
- **Limitations:** screening aid only, not a medical diagnosis. One hospital, and photos include a colour card. Performance on ordinary phone photos is unverified.
# NeoCare AI

AI-assisted screening for newborn jaundice with guidance in Urdu and English.

---

## 1. Project Overview

NeoCare AI is an AI-assisted newborn jaundice screening system designed to provide preliminary risk screening and guidance in Urdu and English.

## 2. Problem Statement

Newborn jaundice requires timely attention. NeoCare AI aims to provide accessible preliminary screening support and understandable guidance.

## 3. Proposed Solution

The system uses image-based machine learning, symptom-related questions, predefined safety rules and trusted medical information.

## 4. Data & Splits

- **Dataset:** NeoJaundice, Xuzhou Central Hospital.
- **Dataset size:** 745 babies and 2,235 images.
- **Licence:** CC0.
- **Source:** https://doi.org/10.6084/m9.figshare.22302559
- **Labels:** Treatment (1 = high risk, 0 = low risk).
- **Class distribution:** 1,302 low-risk images and 933 high-risk images.
- **Data leakage prevention:** Patient-wise splitting into train, validation and test sets (70/15/15).
- **Patient overlap:** Zero overlap.
- **Model inputs:** blood(mg/dL) and Treatment are not used as model input features.
- **Storage:** Raw images are not stored on GitHub. Split CSV files are available in `splits_output/`.

**Label threshold:** Exact threshold requires confirmation from the dataset processing code.

## 5. Key Features

- Newborn image-based screening.
- Image quality assessment.
- MobileNetV2 risk prediction.
- Danger-sign questions.
- Predefined safety rules.
- Urdu and English guidance.
- RAG-based trusted information.

## 6. How It Works

1. User provides a newborn image and age.
2. System checks image quality.
3. MobileNetV2 predicts a risk category.
4. Agent considers prediction and reported symptoms.
5. Python safety rules determine urgency.
6. Trusted information is retrieved.
7. Guidance is provided in Urdu or English.

## 7. Tools & Technologies

- Python
- TensorFlow and Keras
- MobileNetV2
- Pandas
- Scikit-learn
- Pillow
- Streamlit
- Groq API
- RAG
- Git and GitHub

## 8. Safety & Medical Disclaimer

NeoCare AI is a screening-support tool, not a medical diagnostic system. It does not replace a healthcare professional or a clinical bilirubin blood test.

- Predictions may be incorrect.
- A low-risk prediction does not guarantee that a newborn is healthy.
- Danger signs must follow predefined safety rules.
- Medical concerns require professional assessment.
- The system must not recommend medication or treatment doses.

## 9. Dataset Credit

NeoJaundice dataset, Xuzhou Central Hospital, via Figshare.

- DOI: `10.6084/m9.figshare.22302559`
- Licence: CC0

## 10. Limitations

- Dataset comes from one hospital.
- Images include a colour card.
- Performance on ordinary phone photos without a colour card is unverified.
- Model predictions are not guaranteed to be correct.
- The system is not a medical diagnostic device.


## Agent and RAG
- **Safety rules (agent.py):** fixed Python rules decide the urgency (urgent, soon or routine) from the photo result, the baby's age and the danger-sign answers. Any danger sign means "see a doctor now", whatever the photo says. A language model never decides urgency.
- **Explanation (llm.py):** Groq (openai/gpt-oss-120b) explains the result in simple Urdu or English. If Groq fails, ready-written messages are shown, so the app still works.
- **Guidance agent with RAG (guidance.py, rag.py):** parents can ask follow-up questions. The agent searches short notes based on NHS and NICE guidance, answers only from what it finds, and shows its sources. If nothing relevant is found, it says it has no reliable information.
- **Safety:** no diagnosis, no medicine advice, and photos are never sent to the language model.

## Live app
https://neocare-ai.streamlit.app/
(Runs on Python 3.13 on Streamlit Community Cloud.)
