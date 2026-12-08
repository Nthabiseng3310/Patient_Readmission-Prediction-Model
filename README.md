
# Patient Readmission Prediction – Machine Learning Project

## Project Overview

This project focuses on using machine learning to explore whether patient information can help predict hospital readmissions.

Hospital readmissions can put pressure on hospital resources, increase costs and affect patient care. The aim was to investigate whether data could help identify patients who may be at risk of returning to hospital after discharge.

The project uses a dataset containing 3,000 patient records.

## Project Objectives

- Explore patient data and identify patterns linked to readmission.
- Clean and prepare the data for machine learning.
- Select relevant features using statistical tests and feature importance.
- Train and compare different classification models.
- Evaluate model performance and identify its limitations.
- Provide recommendations that could help the hospital improve patient follow-up care.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Databricks / Jupyter Notebook

## Project Process

The project followed these main steps:

1. **Data Auditing and Preprocessing:** Checked data types, missing values and duplicates, encoded categorical variables and prepared numerical features.
2. **Exploratory Data Analysis:** Explored patient characteristics and the distribution of readmission cases.
3. **Feature Selection:** Used statistical tests, mutual information and permutation importance to identify useful predictors.
4. **Model Development:** Built and compared Logistic Regression, Decision Tree and Random Forest models against a Dummy Classifier baseline.
5. **Model Evaluation:** Evaluated the models using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices.
6. **Threshold Analysis:** Tested different probability thresholds to understand the balance between identifying readmissions and generating false alerts.

## Models and Results

The Random Forest was selected as the final model for further investigation.

At the default 0.50 threshold, its reported hold-out results were:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 64.33% |
| Precision | 26.44% |
| Recall | 13.29% |
| F1-score | 17.69% |
| ROC-AUC | 0.4749 |

The threshold analysis showed that lowering the threshold increased recall.

For example, at a threshold of 0.20:

- Precision: 29.8%
- Recall: 76.9%
- F1-score: 43.0%

This means the model identified more patients who experienced readmission, but it also increased the possibility of false alerts.

## Conclusion

The project showed that machine learning can be used to explore patient readmission patterns. However, the results also showed that predicting readmission is not straightforward.

Although the Random Forest was selected for further investigation, its overall predictive performance was weak. Its ROC-AUC of 0.4749 indicates that it did not reliably distinguish between patients who were readmitted and those who were not.

The threshold analysis improved recall, but this came with a trade-off in precision.

The final conclusion is that the current model is not reliable enough for clinical use. More data preparation, better predictors and further model improvement are needed.

## Recommendations to the Hospital

Based on the findings, the following recommendations are suggested:

1. **Improve patient follow-up:** Strengthen follow-up procedures after discharge, especially for patients who may need additional support.

2. **Improve data collection:** Include more relevant patient information, such as medical history, existing conditions, medication information and discharge details, where appropriate.

3. **Do not rely on the model alone:** The current model should not be used to make medical or discharge decisions. Healthcare professionals must remain responsible for patient care.

4. **Further develop the model:** Test additional algorithms and improve model performance using better-quality and more representative data.

5. **Test different thresholds carefully:** Work with healthcare professionals to decide how to balance missed readmissions against unnecessary alerts.

6. **Protect patient information:** Ensure patient data is handled confidentially and that any future model is tested for fairness and potential bias.

## Final Reflection

This project helped me understand that building a machine learning model is not only about achieving high accuracy. It is also about understanding the data, selecting the right features, evaluating the results and recognising the limitations of a model.

One important lesson was that a model can produce predictions without being reliable enough for real-world decisions.

The main goal should always be to develop solutions that are responsible, useful and beneficial to both healthcare professionals and patients.

---

   
