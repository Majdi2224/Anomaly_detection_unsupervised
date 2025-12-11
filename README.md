# Credit Card Fraud Detection Using Unsupervised Learning

## Overview
This project explores **unsupervised anomaly detection** on a highly imbalanced credit card dataset. The goal: detect potentially fraudulent transactions **without using labels during training**.

## Dataset
- Source: [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions over 48 hours
- Features: 28 PCA components (V1–V28), Time, Amount, Class (fraud=1, normal=0)

## Workflow
1. **Data Exploration**: Visualized `Amount` and `Time`, checked class imbalance.
2. **Preprocessing**: Scaled `Amount` using MinMaxScaler, dropped raw `Amount`, `Time`, and `Class` for unsupervised training.
3. **Unsupervised Models**:
   - Isolation Forest → flagged extreme-value anomalies.
   - Autoencoder → learned normal patterns to detect subtle anomalies.
4. **Evaluation**: Revealed `Class` labels for metrics: precision, recall, F1-score, PR-AUC.
5. **Insights**: Autoencoder detected more frauds than Isolation Forest; subtle anomalies can be captured with pattern-based methods.

## Results

| Model             | Anomalies Flagged | Frauds Detected | Recall (fraud) | PR-AUC  |
|------------------|-----------------|----------------|----------------|---------|
| Isolation Forest  | 570             | 146 / 492      | 0.30           | 0.0009  |
| Autoencoder       | 1,425           | 292 / 492      | 0.59           | 0.2516  |

## Key Learnings
- Unsupervised ML can reveal hidden patterns in highly imbalanced datasets.
- Autoencoders are more effective than simple outlier methods for subtle anomalies.
- Evaluating on imbalanced data requires metrics beyond accuracy (precision, recall, PR-AUC).

## Technologies
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Isolation Forest, preprocessing)
- TensorFlow / Keras (Autoencoder)

## Next Steps
- Extend to deep learning architectures for more advanced anomaly detection.
- Explore hybrid approaches combining unsupervised and supervised methods.
