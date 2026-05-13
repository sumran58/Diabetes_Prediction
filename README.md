# # 🩺 Diabetes Prediction using Support Vector Machine (SVM)

A machine learning project that predicts whether a person is **diabetic or non-diabetic** based on diagnostic health measurements. The model is built using a **Support Vector Machine (SVM)** with a linear kernel, trained on the popular **Pima Indians Diabetes Dataset**.

---

## 📌 Project Overview

This project walks through a complete supervised machine learning pipeline for binary classification:

- Loading and exploring the diabetes dataset
- Analyzing class distribution and feature statistics
- Feature scaling with StandardScaler
- Splitting data into training and test sets (stratified)
- Training a linear SVM classifier
- Evaluating accuracy on both training and test data
- Building a real-time prediction system for new patient data

---

## 📁 Project Structure

```
Diabetes_prediction.ipynb    # Main Jupyter Notebook (all code)
diabetes.csv                 # Dataset file (Pima Indians Diabetes Dataset)
README.md                    # Project documentation
```

---

## 🛠️ Requirements

### Python Version
- Python 3.7+

### Libraries

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn
```

| Library | Purpose |
|---|---|
| `pandas` | Loading and exploring the dataset |
| `numpy` | Array operations and data reshaping |
| `scikit-learn` | Preprocessing, model training, and evaluation |

---

## 📊 Dataset

- **File:** `diabetes.csv`
- **Source:** [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Total Records:** 768 patients
- **Features:** 8 diagnostic measurements
- **Target:** `Outcome` (0 = Non-Diabetic, 1 = Diabetic)

### Feature Description

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (2-hour oral glucose tolerance test) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (µU/ml) |
| `BMI` | Body mass index (weight in kg / height in m²) |
| `DiabetesPedigreeFunction` | Diabetes pedigree function (genetic influence score) |
| `Age` | Age in years |

### Class Distribution

```
0 (Non-Diabetic) → Majority class
1 (Diabetic)     → Minority class
```

> ⚠️ **Note:** The dataset is imbalanced (more non-diabetic cases). The notebook acknowledges this but proceeds without resampling due to the small dataset size.

---

## ⚙️ Data Preprocessing

### 1. Feature/Label Separation
```python
X = df.drop(columns=['Outcome'], axis=1)   # Features
y = df['Outcome']                           # Labels
```

### 2. Feature Scaling
All features are standardized to have **zero mean and unit variance** using `StandardScaler`. This is critical for SVM performance, as it is sensitive to the scale of input features.

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 3. Train-Test Split
- **Test size:** 20%
- **Random state:** 2
- **Stratified split** to preserve class proportions in both sets

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2, stratify=y
)
```

---

## 🤖 Model

### Algorithm: Support Vector Machine (SVM)

A **linear kernel SVM** is used for this binary classification task. SVM finds the optimal hyperplane that best separates the two classes (diabetic vs. non-diabetic) with maximum margin.

```python
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, y_train)
```

**Why SVM?**
- Works well on small-to-medium datasets
- Effective in high-dimensional feature spaces
- Robust to overfitting with proper regularization

---

## 📈 Model Evaluation

Accuracy is measured on both training and test sets:

```python
# Training accuracy
train_preds = classifier.predict(X_train)
training_accuracy = accuracy_score(train_preds, y_train)
print("Training Accuracy:", training_accuracy * 100)

# Test accuracy
test_preds = classifier.predict(X_test)
test_accuracy = accuracy_score(test_preds, y_test)
print("Test Accuracy:", test_accuracy * 100)
```

---

## 🔍 Prediction System

The notebook includes a real-time prediction system. Given a new patient's health measurements, the model predicts whether they are diabetic or not.

### Example Input

```python
input_data = (1, 89, 66, 23, 94, 28.1, 0.167, 21)
# (Pregnancies, Glucose, BloodPressure, SkinThickness,
#  Insulin, BMI, DiabetesPedigreeFunction, Age)
```

### Prediction Pipeline

```python
# Step 1: Convert to NumPy array
input_data_as_nparray = np.asarray(input_data)

# Step 2: Reshape for single instance prediction
input_data_reshaped = input_data_as_nparray.reshape(1, -1)

# Step 3: Standardize using the same scaler
std_data = scaler.fit_transform(input_data_reshaped)

# Step 4: Predict
prediction = classifier.predict(std_data)

if prediction[0] == 0:
    print("The person is Non-Diabetic")
else:
    print("The person is Diabetic")
```

> **Output → 0:** Non-Diabetic
> **Output → 1:** Diabetic

---

## ▶️ How to Run

1. Clone or download this repository
2. Place `diabetes.csv` in the same directory (or upload to `/content/` if using Google Colab)
3. Open `Diabetes_prediction.ipynb` in Jupyter Notebook or Google Colab
4. Run all cells from top to bottom

---

## ⚠️ Known Limitations

- **Class Imbalance:** The dataset has more non-diabetic samples than diabetic ones. This can bias the model towards predicting the majority class. Future work should address this with SMOTE or class weighting.
- **Scaler on Prediction Input:** In the prediction system, `scaler.fit_transform()` is used on the single input instead of `scaler.transform()`. For production use, the scaler should be fit only on training data and reused via `transform()` for new inputs.
- **Small Dataset:** Only 768 records — a larger dataset would improve generalization.

---

## 🔮 Future Work

- Fix the scaler issue: use `scaler.transform()` (not `fit_transform`) for new predictions
- Handle class imbalance using SMOTE or `class_weight='balanced'` in SVM
- Compare with other classifiers (Random Forest, Logistic Regression, XGBoost)
- Add cross-validation for more robust evaluation
- Build a simple web interface using Streamlit for non-technical users
- Save the trained model using `joblib` or `pickle` for deployment

---

## 📄 License

This project is for educational purposes. Dataset is publicly available via UCI Machine Learning Repository and Kaggle.
