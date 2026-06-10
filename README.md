# 🌿 Eco-Friendly Product Classifier

> Automatically classifies products as **Eco-Friendly** or **Non-Eco-Friendly** from their text descriptions using NLP + Machine Learning.

**Internship Project** — Devara Sandhya (23691A28E4)  
Madanapalle Institute of Technology & Science  
Summer Internship at SlashMark IT Solutions Pvt. Ltd.

---

## 📌 Overview

This project uses **TF-IDF vectorization** and **Logistic Regression** to analyze product descriptions and detect sustainability indicators. A **Streamlit** web app provides a real-time, user-friendly interface.

### Key Features
- 🔍 Real-time product classification from text descriptions
- 📊 Model evaluation report (confusion matrix, precision, recall, F1-score)
- ⚙️ Modular codebase — easy to extend
- 🌐 Web interface powered by Streamlit

---

## 🗂️ Project Structure

```
eco_friendly_classifier/
├── app.py                  # Streamlit web application
├── preprocess_module.py    # NLP text preprocessing utilities
├── train_model.py          # Model training script
├── generate_dataset.py     # Synthetic dataset generator (2500 samples)
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
└── models/                 # Created after training (git-ignored)
    ├── eco_friendly_model.pkl
    └── tfidf_vectorizer.pkl
```

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.8+ |
| Text Processing | NLTK, Regex |
| Feature Extraction | TF-IDF (Scikit-learn) |
| ML Model | Logistic Regression (Scikit-learn) |
| Web Interface | Streamlit |
| Model Persistence | Joblib |

---

## 🚀 Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/eco-friendly-classifier.git
cd eco-friendly-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate dataset
```bash
python generate_dataset.py
```

### 4. Train the model
```bash
python train_model.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| Accuracy | **97%** |
| Precision | 0.97 |
| Recall | 0.97 |
| F1-Score | 0.97 |

---

## 🔭 Future Enhancements

- Multilingual product description support
- Integration with e-commerce APIs
- Advanced NLP models (BERT, RoBERTa)
- Image-based sustainability indicators
- REST API endpoint for external integration

---

## 📚 References

- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. O'Reilly Media.
- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

---

## 📄 License

MIT License — free to use and modify.
