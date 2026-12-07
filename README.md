IBM HR Analytics: Employee Attrition Prediction using ANN

This project builds an Artificial Neural Network (ANN) using TensorFlow/Keras to predict employee attrition based on the IBM HR Analytics Employee Attrition & Performance dataset. It demonstrates end-to-end data preprocessing, handling class imbalance with class weights, regularization with Dropout and Early Stopping, and model evaluation.

📊 Dataset Overview

Source: IBM HR Analytics Attrition Dataset (Kaggle)

File: WA_Fn-UseC_-HR-Employee-Attrition.csv

Shape: 1,470 rows × 35 columns

Data Quality: 0 missing values, 0 duplicate rows.

Target Variable (Attrition):

No (0): 1,233 employees (~83.9%)

Yes (1): 237 employees (~16.1%)

🛠️ Data Preprocessing

Feature Removal: Dropped non-informative identifier and constant columns: EmployeeNumber, EmployeeCount, StandardHours, and Over18.

Binary Encoding: Mapped binary categorical features (Attrition, Gender, OverTime) to 0 and 1.

One-Hot Encoding: Applied pd.get_dummies(..., drop_first=True) to multi-class categorical columns (BusinessTravel, Department, EducationField, JobRole, MaritalStatus), resulting in 44 input features.

Train-Test Split: Split the dataset into 80% training (1,176 samples) and 20% testing (294 samples) using random_state=1.

Feature Scaling: Standardized all features using StandardScaler fitted strictly on the training set.

⚖️ Handling Class Imbalance

The training set is heavily imbalanced (997 No vs. 179 Yes). Without adjustment, a standard neural network tends to default to predicting the majority class (0).

To address this, inverse-frequency class weights were computed using scikit-learn's compute_class_weight('balanced'):

Class 0 (No Attrition): 0.59

Class 1 (Attrition): 3.28

Passing these weights to model.fit() penalizes errors on the minority class roughly 5.5× more heavily during backpropagation, enabling the model to actively learn attrition patterns.

🧠 Model Architecture

A lightweight Sequential Artificial Neural Network built with Keras (639 trainable parameters):

Layer (Type)

Output Shape

Activation

Parameters

Input

(None, 44)

—

0

Dense

(None, 11)

ReLU

495

Dropout (0.2)

(None, 11)

—

0

Dense

(None, 11)

ReLU

132

Dropout (0.2)

(None, 11)

—

0

Dense (Output)

(None, 1)

Sigmoid

12

Training Configuration

Loss Function: binary_crossentropy

Optimizer: Adam

Validation Split: 20% of the training data

Callbacks: EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

📈 Evaluation Results

Evaluated on the unseen test set (294 employees) using a 0.5 probability threshold:

Confusion Matrix



Predicted: No (0)

Predicted: Yes (1)

Actual: No (0)

145

91

Actual: Yes (1)

29

29

Classification Report

Class

Precision

Recall

F1-Score

Support

0 (No Attrition)

0.83

0.61

0.71

236

1 (Attrition)

0.24

0.50

0.33

58

Accuracy





0.59

294

The notebook also includes Matplotlib plots tracking Training vs. Validation Loss and Training vs. Validation Accuracy across epochs.

🚀 Getting Started

Prerequisites

Make sure you have Python 3.x installed along with the following libraries:

pip install numpy pandas scikit-learn tensorflow matplotlib kagglehub


Running the Notebook

Clone this repository:

git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>


Download the dataset from Kaggle (or run the notebook directly in a Kaggle environment).

Update the CSV file path in pd.read_csv(...) if running locally.

Open and run the Jupyter Notebook:

jupyter notebook


💡 Future Improvements

Hyperparameter Tuning: Experiment with learning rates, layer sizes, and batch sizes to prevent early stopping at epoch 1–6.

Threshold Optimization: Adjust the classification threshold (currently 0.5) using ROC-AUC or Precision-Recall curves to better balance precision and recall for class 1.

Alternative Resampling: Compare class weighting against SMOTE or random oversampling.

Model Comparison: Benchmark the ANN against tree-based models like Random Forest, XGBoost, or LightGBM, which often excel on tabular HR datasets.
