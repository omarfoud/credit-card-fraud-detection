# 💳 Credit Card Fraud Detection with Logistic Regression

This project applies **Logistic Regression** to detect fraudulent credit card transactions.  
It uses a **balanced subset** of the highly imbalanced dataset (`creditcard.csv`) and evaluates performance with accuracy.

---

## 📂 Project Structure

├── card.py # Main script (preprocessing, training, evaluation)
├── creditcard.csv # Dataset (credit card transactions with labels)
├── requirements.txt # Dependencies
└── README.md # Project documentation
---

## ⚙️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/credit-card-fraud-detection.git
cd credit-card-fraud-detection

Run the script:

python card.py

Outputs:

Console prints:

Count of transactions in each class

Accuracy score of the Logistic Regression model

🔬 Approach

Dataset:

creditcard.csv (contains anonymized transaction features + class labels).

Class column is the target:

0 → Legitimate transaction

1 → Fraudulent transaction

Imbalanced Data Handling:

Random undersampling: equal number of legitimate transactions sampled to match fraud cases.

Model:

Logistic Regression

Evaluation:

Accuracy on the balanced dataset.

📊 Example Output

Class distribution:
0    492
1    492
Name: Class, dtype: int64

Accuracy: 0.93

(Accuracy may vary depending on the sample and train-test split.)

📌 Dataset

The dataset (creditcard.csv) comes from the Kaggle Credit Card Fraud Detection Dataset.

👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.