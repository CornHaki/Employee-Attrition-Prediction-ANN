# IBM HR Analytics: Employee Attrition Prediction using ANN

This project uses an **Artificial Neural Network (ANN)** built with **TensorFlow and Keras** to predict employee attrition based on the IBM HR Analytics Employee Attrition & Performance dataset.

The project demonstrates an end-to-end machine learning workflow, including data preprocessing, categorical encoding, feature scaling, class imbalance handling, neural network development, regularization, and model evaluation.

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset Overview](#-dataset-overview)
- [Technologies Used](#-technologies-used)
- [Data Preprocessing](#-data-preprocessing)
- [Handling Class Imbalance](#-handling-class-imbalance)
- [ANN Model Architecture](#-ann-model-architecture)
- [Model Training Configuration](#-model-training-configuration)
- [Model Evaluation](#-model-evaluation)
- [Training Performance Visualization](#-training-performance-visualization)
- [Getting Started](#-getting-started)
- [Future Improvements](#-future-improvements)

## 🎯 Project Overview

Employee attrition refers to the gradual reduction in an organization's workforce when employees leave their jobs.

The objective of this project is to develop an ANN-based binary classification model that predicts whether an employee is likely to leave the organization based on various factors, such as:

- Age
- Department
- Job Role
- Monthly Income
- Job Satisfaction
- Work Experience
- Work-Life Balance
- Overtime
- Years at Company

The target variable is **Attrition**, which has two possible outcomes:

- `0` – No Attrition
- `1` – Yes Attrition

## 📊 Dataset Overview

| Property | Description |
|---|---|
| Dataset | IBM HR Analytics Employee Attrition & Performance |
| Source | Kaggle |
| File Name | `WA_Fn-UseC_-HR-Employee-Attrition.csv` |
| Total Rows | 1,470 |
| Total Columns | 35 |
| Missing Values | 0 |
| Duplicate Rows | 0 |

### Target Variable Distribution

The dataset contains an imbalanced target variable:

| Attrition | Count | Percentage |
|---|---:|---:|
| No (0) | 1,233 | 83.9% |
| Yes (1) | 237 | 16.1% |
| **Total** | **1,470** | **100%** |

This imbalance is important because a model trained without appropriate adjustments may become biased toward predicting the majority class.

## 🛠️ Technologies Used

The following tools and libraries were used:

- **Python** – Primary programming language
- **NumPy** – Numerical computations
- **Pandas** – Data manipulation and analysis
- **Scikit-learn** – Data preprocessing, train-test splitting, class weights, and evaluation
- **TensorFlow** – Deep learning framework
- **Keras** – ANN model development
- **Matplotlib** – Training performance visualization
- **Jupyter Notebook** – Development environment

## 🧹 Data Preprocessing

Before training the ANN, the dataset was cleaned and transformed into a suitable numerical format.

### 1. Feature Removal

The following columns were removed:

| Column | Reason |
|---|---|
| EmployeeNumber | Employee identifier, not useful as a predictive feature |
| EmployeeCount | Constant column |
| StandardHours | Constant column |
| Over18 | Constant column |

### 2. Binary Encoding

Binary categorical features were converted into numerical values:

- `Attrition`: No → 0, Yes → 1
- `Gender`: Female → 0, Male → 1
- `OverTime`: No → 0, Yes → 1

### 3. One-Hot Encoding

One-Hot Encoding was applied to multi-category categorical features using:

```python
pd.get_dummies(data, drop_first=True)
```

The following columns were encoded:

- BusinessTravel
- Department
- EducationField
- JobRole
- MaritalStatus

The `drop_first=True` parameter removes the first category from each encoded feature to avoid redundant dummy variables.

After preprocessing, the dataset contained **44 input features**.

### 4. Train-Test Split

The dataset was divided into training and testing sets:

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training Set | 1,176 | 80% |
| Testing Set | 294 | 20% |

The split was performed using:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=1
)
```

### 5. Feature Scaling

`StandardScaler` was used to standardize the input features.

The scaler was fitted only on the training data and then applied to the test data to prevent data leakage.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

## ⚖️ Handling Class Imbalance

One of the main challenges in this dataset is the imbalance between employees who leave and those who stay.

The training dataset contains:

- **997 employees** with No Attrition (Class 0)
- **179 employees** with Yes Attrition (Class 1)

A model trained without addressing this imbalance may favor the majority class and fail to identify employees who are likely to leave.

### Class Weight Calculation

To address this issue, inverse-frequency class weights were calculated using Scikit-learn's `compute_class_weight()`.

```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
```

The calculated class weights were:

| Class | Description | Weight |
|---|---|---:|
| 0 | No Attrition | 0.59 |
| 1 | Yes Attrition | 3.28 |

The minority class receives a higher weight, meaning that misclassifying an employee who leaves has a greater impact on the training loss.

These weights were passed to `model.fit()` during training.

## 🧠 ANN Model Architecture

A lightweight Sequential Artificial Neural Network was developed using TensorFlow/Keras.

The network consists of:

- One input layer with 44 features
- Two hidden Dense layers with 11 neurons each
- Dropout layers for regularization
- One output neuron with Sigmoid activation

### Model Architecture Summary

| Layer | Output Shape | Activation | Parameters |
|---|---|---|---:|
| Input | (None, 44) | — | 0 |
| Dense | (None, 11) | ReLU | 495 |
| Dropout (0.2) | (None, 11) | — | 0 |
| Dense | (None, 11) | ReLU | 132 |
| Dropout (0.2) | (None, 11) | — | 0 |
| Dense (Output) | (None, 1) | Sigmoid | 12 |
| **Total** | | | **639** |

**Total trainable parameters: 639**

### Why These Layers?

**ReLU Activation**

ReLU is used in the hidden layers to introduce non-linearity and help the network learn complex patterns.

**Dropout (0.2)**

Dropout randomly disables 20% of the neurons during training to reduce overfitting and improve generalization.

**Sigmoid Activation**

The output layer uses Sigmoid activation to produce a probability between 0 and 1 for binary classification.

## ⚙️ Model Training Configuration

The following configuration was used to train the ANN:

| Parameter | Configuration |
|---|---|
| Model | Sequential ANN |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Evaluation Metric | Accuracy |
| Validation Split | 20% |
| Dropout Rate | 0.2 |
| Early Stopping Monitor | `val_loss` |
| Early Stopping Patience | 5 |
| Restore Best Weights | True |

### Early Stopping

Early Stopping was implemented to monitor validation loss during training.

```python
EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
```

This callback stops training when the validation loss fails to improve for five consecutive epochs and restores the model weights from the best validation-loss epoch.

## 📈 Model Evaluation

The trained model was evaluated on the unseen test dataset containing **294 employees**.

A probability threshold of `0.5` was used to convert predicted probabilities into binary class labels.

### Confusion Matrix

The confusion matrix summarizes the model's predictions:

| Actual / Predicted | No (0) | Yes (1) |
|---|---:|---:|
| **No (0)** | 145 | 91 |
| **Yes (1)** | 29 | 29 |

Where:

- **True Negative (TN):** 145 – Correctly predicted employees who stayed.
- **False Positive (FP):** 91 – Predicted attrition, but the employees stayed.
- **False Negative (FN):** 29 – Failed to identify employees who left.
- **True Positive (TP):** 29 – Correctly identified employees who left.

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| 0 (No Attrition) | 0.83 | 0.61 | 0.71 | 236 |
| 1 (Attrition) | 0.24 | 0.50 | 0.33 | 58 |
| **Accuracy** | | | **0.59** | **294** |

### Understanding the Results

- **Accuracy (59%):** The model correctly classified approximately 59% of the test samples.
- **Precision (0.24) for Class 1:** Of the employees predicted to leave, approximately 24% actually left.
- **Recall (0.50) for Class 1:** The model identified 50% of the employees who actually left.
- **F1-Score (0.33) for Class 1:** Indicates that there is still considerable room for improvement in balancing precision and recall.

Since employee attrition is an imbalanced classification problem, accuracy alone is not sufficient to evaluate model performance. Precision, recall, and F1-score are also important.

## 📉 Training Performance Visualization

The notebook includes Matplotlib visualizations to monitor the ANN's performance during training.

### 1. Accuracy Curve

The accuracy curve displays the changes in training and validation accuracy across epochs.

<img src="https://res.cloudinary.com/dtz0urit6/image/upload/q_auto:best,f_webp/cloudinary-tools-uploads/drlgshotbt2sqe5rb2e0" alt="Accuracy" border="0">

### 2. Loss Curve

The loss curve illustrates how training and validation loss change throughout the training process.

<img src="https://res.cloudinary.com/dtz0urit6/image/upload/q_auto:best,f_webp/cloudinary-tools-uploads/meoj9qmmrewierdvizxt" alt="Loss" border="0">

> **Note:** Place your actual accuracy and loss graph images inside an `images` folder in the repository. Update the image paths above if your filenames are different.

## 🚀 Getting Started

Follow these steps to run the project locally.

### Prerequisites

Make sure you have Python 3.x and Jupyter Notebook installed.

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
```

Navigate to the project directory:

```bash
cd <your-repo-name>
```

### 2. Install Dependencies

Install the required Python libraries:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib kagglehub jupyter
```

### 3. Download the Dataset

Download the **IBM HR Analytics Employee Attrition & Performance** dataset from Kaggle.

Dataset file:

```text
WA_Fn-UseC_-HR-Employee-Attrition.csv
```

Place the CSV file in the appropriate project directory or update the file path in the notebook's `pd.read_csv()` statement.

### 4. Run the Jupyter Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute the cells sequentially.

## 💡 Future Improvements

Although the ANN provides a starting point for predicting employee attrition, several improvements can be explored.

### 1. Hyperparameter Tuning

Experiment with different:

- Learning rates
- Hidden layer sizes
- Number of hidden layers
- Batch sizes
- Dropout rates

Investigate training stability and the early stopping behavior observed around epochs 1–6.

### 2. Threshold Optimization

The current classification threshold is `0.5`.

Experiment with different thresholds using ROC-AUC and Precision-Recall curves to find a better balance between precision and recall for the minority class.

### 3. Alternative Resampling Techniques

Compare class weighting with other approaches, such as:

- SMOTE (Synthetic Minority Over-sampling Technique)
- Random Oversampling

### 4. Model Comparison

Compare the ANN's performance against traditional machine learning algorithms, such as:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM

These comparisons can help determine which model performs better on structured HR data.

## 👨‍💻 Author

**Dimpal Baishya**

- GitHub: [CornHaki](https://github.com/CornHaki)
- LinkedIn: [Dimpal Baishya](https://www.linkedin.com/in/dimpalbaishya/)

---

⭐ If you find this project useful, consider giving the repository a star!
