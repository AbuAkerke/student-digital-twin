# Student Digital Twin: Exam Score Modeling

Can six academic and behavioral inputs predict an exam score more accurately than a simple baseline? This follow-up to my CSS 324 project compares linear regression and random forest on the same held-out students.

## Results

| Model | Holdout MAE (exam-score points) |
| --- | ---: |
| Training median | 2.81 |
| Linear regression | **1.27** |
| Random forest | 1.35 |

Linear regression had the lowest error on this split. See [results.json](results.json) for the full metrics and dataset fingerprint.

![Mean absolute error on the holdout: 2.81 for the training median, 1.27 for linear regression, and 1.35 for random forest.](exam-score-models.png)

## Data and method

- **Source:** [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors), published by Lai Nguyen.
- **Inputs:** study hours, attendance, sleep hours, previous scores, tutoring sessions, and physical activity.
- **Evaluation:** 5,285 training records and 1,322 held-out records from a fixed 80/20 split. The baseline predicts the median of the training scores. All three models use the same split and the same MAE metric.
- **Scope:** The results describe one dataset and one split. The analysis preserves the source scores, including one score of 101. The earlier [Streamlit classification demo](https://github.com/230101010/student-digital-twin) uses a different target.

## Reproduce the analysis

Download `StudentPerformanceFactors.csv` from the linked source. With Python 3.12, run the following commands from the repository directory:

```bash
python -m pip install -r requirements.txt
python analyze.py /path/to/StudentPerformanceFactors.csv --out results
```

The script writes `results/results.json` and `results/exam-score-models.png`. A verified run is included in the repository.

*Abu Akerke, Statistics and Data Science, SDU University*
