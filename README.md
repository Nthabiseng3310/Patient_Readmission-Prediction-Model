# Patient_Readmission-Prediction-Model
This repositry host a prediction model based on the return of a clinic patients within 30days of discharge

# Patient Readmission Prediction

## Project Overview
This project uses Machine Learning to predict whether a patient is likely to be readmitted to hospital. The goal was to explore patient information and build a model that could help identify patients who may need extra attention after discharge.

## Dataset
The dataset contained 3,000 patient records.

The six features used in the final model were:
- Age
- Length of Stay
- Number of Diagnoses
- Blood Pressure
- Blood Sugar Levels
- Previous Admissions

## Project Process
I started by exploring and cleaning the data, checking for missing values and outliers, and performing Exploratory Data Analysis (EDA).

I then prepared the data for Machine Learning and trained three models:
- Logistic Regression
- Decision Tree
- Random Forest

I compared the models using accuracy, precision, recall, F1-score and ROC-AUC.

## Final Model: Decision Tree
I selected the Decision Tree model because it performed better in identifying readmitted patients than the Random Forest model. Although Random Forest had higher accuracy, it missed more readmissions.

I also tested different classification thresholds and selected a threshold of 0.20 to improve recall.

At this threshold, the model achieved:
- Precision: 29.8%
- Recall: 76.9%
- F1-score: 43.0%

## Conclusion
This project helped me understand the full Machine Learning process, from data cleaning and EDA to model training and evaluation.

The Decision Tree model was selected because identifying more patients at risk of readmission was the priority. However, the model still needs improvement and further testing before it could be considered for real-world use.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.
