# Email Spam Detection Engine & Web Application

An end-to-end Machine Learning and Natural Language Processing (NLP) application designed to classify raw email content as either **Ham** (Legitimate) or **Spam** (Unsolicited). The pipeline leverages `SpaCy` lemmatization, `TF-IDF` feature vectorization, synthetic oversampling (`SMOTE`) for handling class imbalance, and a probability-calibrated `Support Vector Classifier (SVC)`. The model is deployed via an interactive `Streamlit` web interface.

---

## Project Features

- **Advanced Text Preprocessing:** Clean text using SpaCy's English lemmatization engine, removing stop-words and punctuation while preserving linguistic root context.
- **Robust Feature Vectorization:** Converts unstructured text into sparse numeric matrix representation via TF-IDF.
- **Class Imbalance Mitigation:** Integrates `SMOTE` (Synthetic Minority Over-sampling Technique) inside an isolated pipeline to balance class representation during training without data leakage.
- **High Performance Estimator:** Probability-calibrated Support Vector Machine (`SVC`) achieving **98.57% accuracy** on unseen test data.
- **Interactive Web App:** User-friendly interface built with Streamlit for real-time email subject and body spam classification.
- **Serialized Model Artifact:** Entire preprocessing and model pipeline packaged into a single `email_spam_model.pkl` binary using `joblib`.

---

## Model Performance Summary

| Metric        | Ham (Legitimate) | Spam (Unsolicited) | Macro Avg | Weighted Avg |
| :------------ | :--------------: | :----------------: | :-------: | :----------: |
| **Precision** |       0.99       |        0.97        |   0.98    |     0.99     |
| **Recall**    |       1.00       |        0.92        |   0.96    |     0.99     |
| **F1-Score**  |       0.99       |        0.94        |   0.97    |     0.99     |
| **Accuracy**  |        -         |         -          |     -     |  **98.57%**  |

---

## Project Structure

```text
.
├── email.csv                  # Dataset containing email text and labels
├── Spam_Detection.ipynb       # Jupyter notebook for EDA, preprocessing, and training
├── app.py                     # Streamlit web application
├── email_spam_model.pkl       # Serialized ML pipeline model
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```
