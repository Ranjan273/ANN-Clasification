# Customer Churn Prediction using Artificial Neural Networks (ANN)

An end-to-end Deep Learning classification project that predicts whether a bank customer is likely to leave (churn) or stay, built using an Artificial Neural Network (ANN) and deployed as an interactive web application.

## 📌 Project Overview

Customer retention is critical in the banking and financial services sector. This project uses demographic and account data (`Churn_Modelling.csv`) to train a binary classification neural network (`model.h5`) capable of estimating churn probability for individual customers.

## 📂 Repository Structure

```text
ANN-Clasification/
├── Churn_Modelling.csv          # Dataset containing customer features and churn labels
├── experiments.ipynb            # Data preprocessing, feature engineering, and ANN model training
├── prediction.ipynb             # Notebook for loading saved artifacts and testing predictions
├── app.py                       # Web application script for real-time churn prediction
├── model.h5                     # Trained Keras/TensorFlow ANN model
├── Label_encoder_gender.pkl     # Saved LabelEncoder for the 'Gender' feature
├── oneHot_Encoder_Geo.pkl       # Saved OneHotEncoder for the 'Geography' feature
├── scaler.pkl                   # Saved StandardScaler for numerical feature scaling
└── requirements.txt             # Python dependencies required to run the project

🛠️ Tech Stack & Libraries
Language: Python

Deep Learning: TensorFlow / Keras

Data Manipulation & Preprocessing: Pandas, NumPy, Scikit-learn

Serialization: Pickle (.pkl) & HDF5 (.h5)

Web App: Streamlit (update to Flask/Gradio if applicable)

🚀 Getting Started
1. Clone the Repository
git clone [https://github.com/Ranjan273/ANN-Clasification.git](https://github.com/Ranjan273/ANN-Clasification.git)
cd ANN-Clasification
2. Create a Virtual Environment & Install Dependencies
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
3. Run the Application
streamlit run app.py

⚙️ Workflow & Pipeline
Data Preprocessing (experiments.ipynb):

Dropped irrelevant columns (e.g., RowNumber, CustomerId, Surname).

Applied Label Encoding to binary categorical features (Gender) and saved as Label_encoder_gender.pkl.

Applied One-Hot Encoding to multi-class categorical features (Geography) and saved as oneHot_Encoder_Geo.pkl.

Standardized numerical features (CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary) using StandardScaler and saved as scaler.pkl.

Model Training (experiments.ipynb):

Built a Sequential Artificial Neural Network with dense hidden layers (ReLU activation) and a Sigmoid output layer for binary classification.

Trained using the Adam optimizer and Binary Cross-Entropy loss, saving the final weights to model.h5.

Inference & Deployment (prediction.ipynb & app.py):

Loaded the serialized encoders, scaler, and model.h5 to transform user inputs and output real-time churn probabilities.

📊 Input Features
The model takes the following customer attributes as input:

Credit Score

Geography (France, Spain, Germany)

Gender (Male, Female)

Age

Tenure (Years with the bank)

Account Balance

Number of Products

Has Credit Card (Yes/No)

Is Active Member (Yes/No)

Estimated Salary



