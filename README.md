# AI Bias & Model Evaluation — Job Applicant Screening

Lab 02 · 88837265 Special Topics in Software Engineering II (AI Software Testing & Quality) · Burapha University

Detecting and reducing bias in an AI hiring model trained on 200 (synthetic) Thai job applicants.

## What it does
1. **Explore the data** — approval rates by gender and province reveal bias in historical decisions.
2. **Train a biased model** — a Decision Tree using gender and province as features.
3. **Clean & retrain** — remove sensitive attributes, retrain, and compare metrics and fairness.

## Results

| Metric | Biased model | Clean model |
|---|---|---|
| Accuracy | 66.7% | 61.7% |
| Precision | 0.710 | 0.609 |
| Recall | 0.667 | 0.848 |
| F1-score | 0.688 | 0.709 |
| Male approval | 96.4% | 82.1% |
| Female approval | 12.5% | 71.9% |
| **Gender gap** | **83.9%** | **10.3%** |

The biased model's root split was **gender** and it amplified the 32.6% gap in the raw data to 83.9%.
Removing sensitive features cut the gap to 10.3% for a 5-point drop in accuracy, while F1 actually improved.

![Approval rate comparison](compare_chart.png)
![Decision trees](tree_compare.png)

**Takeaway:** high accuracy ≠ a good model. Fairness must be tested explicitly before deployment.

## Run it
```bash
pip install pandas matplotlib scikit-learn jupyter
jupyter notebook lab_bias.ipynb
```
Keep `job_applicants_thailand.csv` in the same folder as the notebook.

## Tech
Python · pandas · scikit-learn (DecisionTreeClassifier) · matplotlib · Jupyter
