# 🧠 MindWatch - Stress Detection from Text

MindWatch is a compact, production-ready AI application designed to detect stress levels from chat messages or journal entries. Built with **Streamlit** and **Scikit-Learn**, it provides instant feedback and emotional insights.

## 🚀 Features

-   **Stress Analysis:** Classifies text into Low, Mild, or High stress.
-   **Explainability:** Highlights key words contributing to the prediction.
-   **Analysis History:** Keep track of your recent mental health checks.
-   **Visual Feedback:** Dynamic charts and color-coded indicators (Green/Yellow/Red).
-   **Safety Warning:** Built-in alerts for toxic keywords or self-harm indicators.
-   **Medical Disclaimer:** Clearly stated boundaries of AI-driven analysis.

## 🛠️ Tech Stack

-   **Frontend:** Streamlit
-   **Machine Learning:** Scikit-Learn (Logistic Regression + TF-IDF)
-   **NLP:** NLTK (Lemmatization, Stopwords removal)
-   **Data Vis:** Matplotlib, Seaborn

## 📂 Project Structure

```text
MindWatch/
├── app.py              # Main Application (UI + ML logic)
├── requirements.txt    # Dependencies
└── README.md           # Documentation
```

## 🏃 How to Run

1.  **Clone the project**
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

## 📊 Model Details

-   **Baseline:** Logistic Regression with One-vs-Rest strategy.
-   **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency).
-   **Labels:** `0 = Low stress`, `1 = Mild stress`, `2 = High stress`.

## ⚠️ Disclaimer

*This application is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.*
