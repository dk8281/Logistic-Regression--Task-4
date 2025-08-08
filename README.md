# Logistic-Regression--Task-4
# Logistic Regression Binary Classification

## Overview
This project is part of Task 4 of the AI & ML Internship program.  
The objective is to build a **binary classifier** using Logistic Regression, evaluate it with multiple metrics, and understand concepts like the **sigmoid function**, **threshold tuning**, and **evaluation metrics**.

## Dataset
- Source: Provided as `data.csv` (Breast Cancer Wisconsin dataset)
- Target variable: `diagnosis`  
  - Malignant (M) → 1  
  - Benign (B) → 0  
- Shape: 569 rows × 33 columns  
- Preprocessing:
  - Dropped `id` and `Unnamed: 32` columns
  - Encoded `diagnosis` to numeric values

## Steps Performed
1. **EDA (Exploratory Data Analysis)**  
   - Checked dataset shape, info, missing values  
   - Plotted feature distributions and target class balance  
   - Generated correlation heatmap  
2. **Data Cleaning**  
   - Removed unnecessary columns  
   - Handled categorical encoding for target variable  
3. **Modeling**  
   - Split dataset into training (80%) and testing (20%)  
   - Standardized features using `StandardScaler` (after train-test split to avoid data leakage)  
   - Trained Logistic Regression model using `scikit-learn`  
4. **Evaluation**  
   - Confusion Matrix  
   - Precision, Recall, F1-score  
   - ROC Curve & AUC score  
5. **Threshold Tuning**  
   - Changed classification threshold from default 0.5 to 0.4 and compared results  
6. **Sigmoid Function Visualization**  
   - Explained how the sigmoid function maps any real number to a probability between 0 and 1  

## Results
- Accuracy: ~96%  
- Precision: ~97.5%  
- Recall: ~92.86%  
- ROC-AUC: ~0.996  

## Tools & Libraries
- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  


