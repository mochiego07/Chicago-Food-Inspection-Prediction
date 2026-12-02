# Chicago-Food-Inspection-Prediction
Predicting Chicago food inspection failures using logistic regression and evaluating classification performance.
# Predicting Chicago Food Inspection Failure

**SDS 307 — Modern Regression Analysis | Individual coursework project | 2026**  
**Author:** Aigerim Sagymbayeva

## Question

Can we predict whether a Chicago food inspection will **Pass or Fail** using information such as the facility's risk category, facility type, inspection type, and date? Which factors are associated with higher or lower odds of failure?

## Data

**Dataset note:** The results presented in this README and the accompanying presentation are based on the Chicago Food Inspections dataset accessed on November 24, 2026. As this dataset is regularly updated, rerunning the notebook with the latest data may produce different results.

- **Source:** [City of Chicago Data Portal — Food Inspections](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5)
- **Data accessed:** November 24, 2026
- **What one row represents:** One food inspection record
- **Original data:** 318,944 rows and 17 columns
- **After cleaning:** 226,541 inspections, keeping only **Pass** and **Fail** outcomes and valid risk categories
- **Target:** `Fail = 1`, `Pass = 0`; about 27.1% of the cleaned inspections were failures

The model uses **Risk, Facility Type, Inspection Type, Year, and Month**. Encoding categorical variables produces **24 model predictors**. The recorded violations were excluded because they could reveal information from the inspection itself (data leakage).

## Method

I trained a **logistic regression** model because the outcome has two classes: Pass and Fail. I first fitted a simple model using Year and Month, then a fuller model with 24 encoded predictors to study additional associations.

The data was split into **70% training and 30% testing**, preserving the outcome proportions. The feature scaler was fitted only on training data. I also compared **L2 regularization** settings (`C = 0.01, 1, 100`) and explored how changing the classification threshold affects precision and recall.

## Main result

The full model achieved **72.92% test accuracy**, but predicting **Pass for every inspection** would already achieve **72.91%**. At the usual threshold of 0.5, it identified only **341 of 18,410 actual failures** (**1.85% failure recall**), so accuracy alone hid its poor ability to detect failures.

Lowering the threshold to **0.3** raised failure recall to **53.4%**, at the cost of more false alarms (precision **38.3%**). The strongest modeled associations included inspection type, but these relationships should not be interpreted as causal effects.

![Full-model odds ratios and failure-class performance at different decision thresholds](model_results.png)

*Figure: Left — selected odds ratios from the full logistic model; right — precision, recall, and F1 score for the Fail class at different decision thresholds. The threshold comparison is exploratory, not a validated choice of an optimal cutoff.*

## What I learned

A classifier can have reasonable-looking accuracy while missing nearly all the cases that matter most. Comparing performance with a simple baseline and checking recall, precision, and the confusion matrix gives a more useful assessment than accuracy alone.

## Project files and reproducibility

| File | Description |
|---|---|
| [`Chicago_Food_Inspections_Analysis.ipynb`](Chicago_Food_Inspections_Analysis.ipynb) | Notebook with data preparation, models, evaluation, and visualizations |
| [`Chicago_Food_Inspections_Presentation.pdf`](Chicago_Food_Inspections_Presentation.pdf) | Presentation summarizing the project |
| [`model_results.png`](model_results.png) | Plot of odds ratios and classification-threshold trade-off |

**To run:** Open the notebook in Jupyter or Google Colab, install its imported Python packages (`pandas`, `numpy`, `matplotlib`, `scikit-learn`), and execute its cells in order. It downloads the dataset from the official City of Chicago CSV endpoint, so **row counts and results may change** as the public dataset is updated. The numbers above are from the saved notebook outputs, not a promise of identical results on future downloads.
