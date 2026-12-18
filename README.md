# PickMe: AI Resume Screening Prediction Using Machine Learning

**Subject:** Fundamentals of Machine Learning

**Lecturer:** Mr. HIM Soklong

**Team:** Team 6

## 1. Project Overview

PickMe is our career readiness platform designed to help
students prepare for their professional careers. It includes
three main features: an AI CV Builder, AI Interview Simulator and a self-discovery feature.

For this machine learning project, we focus specifically
on the AI CV Builder.

Since PickMe does not have its own user data yet, we use
a synthetic resume screening dataset from Kaggle to
explore how machine learning could be integrated into
the platform.

### 1.1 Business Question

Can machine learning predict whether a candidate is
likely to pass the initial resume screening stage based
on their experience, qualifications, skills and other
resume-related information?

### 1.2 Project Objectives

- Explore and prepare the resume screening dataset.
- Train and tune six different classification models.
- Compare all models using the same dataset and
  evaluation metrics.
- Select a suitable model for the PickMe prototype.
- Develop a simple web application to demonstrate
  the selected model.

This project is a proof of concept using synthetic data
and is not intended to make real hiring decisions yet. 

## 2. Dataset

### 2.1 Dataset Source

We used the AI-Driven Resume Screening Dataset from Kaggle
because PickME does not have its own user data yet.

- **Source:** Kaggle
- **Dataset:** AI-Driven Resume Screening Dataset
- **Number of records:** 30,000
- **Data type:** Synthetic data
- **Problem type:** Binary classification
- **Dataset link:** [AI-Driven Resume Screening Dataset](https://www.kaggle.com/datasets/sonalshinde123/ai-driven-resume-screening-dataset)

### 2.2 Input Features

| Feature | Description |
|---|---|
| years_experience | Candidate's years of experience |
| skills_match_score | How closely the candidate's skills match the requirements |
| education_level | Candidate's education level |
| project_count | Number of projects completed |
| resume_length | Length of the candidate's resume |
| github_activity | Candidate's GitHub activity |
| projects_per_year_smoothed | Engineered feature representing projects relative to years of experience |

The original dataset contains six input features.
We added one additional feature during feature engineering,
bringing the total to seven input features.

The new feature is calculated as:

`projects_per_year_smoothed = project_count / (years_experience + 1)`

Adding 1 prevents division by zero for candidates
with no work experience.


### 2.3 Target Variable

The target variable is `shortlisted`, which represents
whether a candidate passes the initial resume screening stage.

| Class | Encoded Value | Number of Records |
|---|---:|---:|
| Yes (Shortlisted) | 1 | 20,966 |
| No (Not Shortlisted) | 0 | 9,034 |
| Total | | 30,000 |

Since the dataset contains more shortlisted candidates
than non-shortlisted candidates, we use Macro F1-score
as our main evaluation metric to give equal importance
to both classes.


## 3. Methodology

### 3.1 Data Preparation

- Checked the dataset for missing values and duplicates.
- Conducted exploratory data analysis (EDA) to understand the dataset.
- Created a new feature, `projects_per_year_smoothed`.
- Encoded the target variable as Yes = 1 and No = 0.
- Split the dataset into 80% training (24,000 records) and 20% testing (6,000 records) using stratified sampling with a random state of 42.

### 3.2 Preprocessing

We used the following preprocessing methods:

- StandardScaler for the six numerical features.
- OneHotEncoder for the education level feature.
- Scikit-learn Pipeline to combine preprocessing and model training.

All six models use the same shared raw feature files. Scaling and encoding are fitted inside the pipeline during cross-validation to avoid data leakage.

### 3.3 Model Training

Our team trained and compared six classification models:

1. Decision Tree
2. Gaussian Naive Bayes
3. K-Nearest Neighbors (KNN)
4. Logistic Regression
5. Random Forest
6. Support Vector Machine (SVM)

We also used a Dummy Classifier that predicts the majority class as our baseline.

Each team member trained and tuned their own model using the shared training dataset. The final models were evaluated on the same held-out test dataset.

### 3.4 Model Evaluation

We used GridSearchCV with five-fold stratified cross-validation to tune the models, using Macro F1-score as the scoring metric.

The models were compared using the following metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score (primary metric)
- ROC AUC
- Training time

We also compared training, cross-validation and testing scores to check for potential overfitting.


## 4. Model Comparison and Results

### 4.1 Model Performance

The table below summarises the performance of all six models and the Dummy Classifier.

| Model | Accuracy | Macro Precision | Macro Recall | Test Macro F1 | CV Macro F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 0.9055 | 0.8918 | 0.8812 | 0.8862 | 0.8915 | 0.9668 |
| Logistic Regression | 0.9052 | 0.8890 | 0.8844 | 0.8867 | 0.8900 | 0.9648 |
| Random Forest | 0.9008 | 0.8860 | 0.8758 | 0.8807 | 0.8888 | 0.9636 |
| KNN | 0.9000 | 0.8845 | 0.8755 | 0.8798 | 0.8847 | 0.9615 |
| Gaussian Naive Bayes | 0.8860 | 0.8590 | 0.8843 | 0.8695 | 0.8741 | 0.9537 |
| Decision Tree | 0.8890 | 0.8729 | 0.8596 | 0.8658 | 0.8733 | 0.9486 |
| Dummy Classifier | 0.6988 | 0.3494 | 0.5000 | 0.4114 | 0.4114 | 0.5000 |

### 4.2 Key Findings

- All six models performed better than the Dummy Classifier.
- SVM achieved the highest CV Macro F1-score and ROC AUC.
- Logistic Regression achieved the highest test Macro F1-score.
- Random Forest showed the largest training-test gap.
- Logistic Regression had the smallest training-test gap among the six individual models.

### 4.3 Recommended Model

We selected **Logistic Regression** for the PickMe proof of concept.

Although SVM achieved a slightly higher cross-validation score, the difference between the two models was small. We chose Logistic Regression because it performed well, was easier to explain and had a shorter reported training time.

Since PickMe does not have its own user data yet, this model is a starting point rather than a final solution.

The detailed results and visualisations can be found in the [Model Comparison Notebook](notebooks/03_model_comparison.ipynb) and [Comparison Results](results/model_comparison.csv).



## 5. Repository Structure

```
Team6-PickMe-Resume-Screening/
├── .gitignore
├── README.md
├── requirements.txt
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_ingi_decision_tree.ipynb
│   ├── 02_kimhong_gaussian_nb.ipynb
│   ├── 02_meytan_logistic_regression.ipynb
│   ├── 02_nisay_random_forest.ipynb
│   ├── 02_sindy_knn.ipynb
│   ├── 02_yohana_svm.ipynb
│   └── 03_model_comparison.ipynb
├── results/
│   └── predictions/
└── slides/
```

| Folder / File | Description |
|---|---|
| `app/` | Gradio demo application |
| `data/raw/` | Original dataset |
| `data/processed/` | Shared training and testing datasets |
| `models/` | Saved trained models |
| `notebooks/` | EDA, preprocessing, individual models and model comparison |
| `results/` | Individual evaluation results and final comparison results |
| `results/predictions/` | Model predictions and probability scores |
| `slides/` | Final presentation slides |
| `.gitignore` | Excludes local environments and unnecessary files from Git tracking |
| `README.md` | Project overview and instructions |
| `requirements.txt` | Required Python libraries and versions |


## 6. Installation and Setup

### 6.1 Prerequisites

- Python 3.14 (developed using Python 3.14.2)
- Git
- VS Code or Jupyter Notebook

### 6.2 Clone the Repository

```bash
git clone https://github.com/heng-nisay/Team6-PickMe-Resume-Screening.git
cd Team6-PickMe-Resume-Screening
```

### 6.3 Create a Virtual Environment

For macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 6.4 Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### 6.5 Verify the Installation

```bash
python -m pip check
```

If the installation is successful and there are no
dependency conflicts, the expected output is:

```text
No broken requirements found.
```


## 7. Running the Notebooks

Open the repository in VS Code or launch Jupyter Notebook:

```bash
jupyter notebook
```

Select the Python kernel associated with the `.venv` environment.

Run the notebooks in the following order:

### Step 1: EDA and Preprocessing

Run `notebooks/01_eda_preprocessing.ipynb`.

This notebook explores the dataset, performs feature engineering, prepares the shared training and testing datasets, and establishes the baseline.

### Step 2: Individual Models

Run the following six notebooks:

- `02_ingi_decision_tree.ipynb`
- `02_kimhong_gaussian_nb.ipynb`
- `02_meytan_logistic_regression.ipynb`
- `02_nisay_random_forest.ipynb`
- `02_sindy_knn.ipynb`
- `02_yohana_svm.ipynb`

These notebooks train, tune and evaluate the individual models, then export the results, predictions and trained model files.

The six individual model notebooks can be run in any order after Step 1 is completed.

### Step 3: Model Comparison

Run `notebooks/03_model_comparison.ipynb`.

This notebook combines the individual model results, compares their performance, generates comparison charts and recommends a suitable model for the PickMe prototype.

Use Restart and Run All for each notebook to ensure that all cells execute in the correct order.


## 8. Demo Application

We developed a Gradio web application to demonstrate how our selected Logistic Regression model could be integrated into PickMe.

### 8.1 ML Screening Simulator

The application allows users to select and test all six trained
classification models, with Logistic Regression selected as
the default recommended model.

Users enter six candidate features:

- Years of experience
- Skills match score
- Education level
- Project count
- Resume length
- GitHub activity

The application automatically calculates the seventh feature,
`projects_per_year_smoothed`.

Users can view the predicted shortlisting outcome, estimated
probability and compare predictions from all six models using
the same candidate information.

The application loads the saved trained models without
retraining them.

### 8.2 CV Fit & Improvement

This feature allows users to upload a CV in PDF, DOCX or TXT
format or paste their CV text and enter a target job title
and job description.

The application extracts candidate information and identifies
relevant keywords and skills from the job requirements.

Users can review and adjust the keyword checklist, education
level, years of experience, project count and GitHub activity.

The skills match score, resume length and smoothed projects
per year are calculated automatically.

The extracted features are then passed to the trained
Logistic Regression model to generate a simulated
shortlisting prediction.

The application also provides suggestions to help candidates
improve their CV before applying.

CV feature extraction and keyword matching use rule-based
methods, while the shortlisting prediction uses machine
learning.

### 8.3 Running the Application

After installing the required libraries and activating the virtual environment, run the following command from the project root:

```bash
python app/app.py
```

Open the local URL displayed in the terminal to access the application.

ChatGPT was used to assist with application development and debugging.

### 8.4 Demo Screenshots

**ML Screening Simulator**

![ML Screening Simulator](slides/ml-screening-demo.png)

**CV Fit & Improvement**

![CV Fit and Improvement](slides/cv-fit-demo.png)

## 9. Team Members and Contributions

Each team member was responsible for training, tuning and evaluating their own classification model, while also contributing to shared project tasks.

| Name | GitHub Username | Algorithm | Notebook | Shared Tasks |
|---|---|---|---|---|
| Heng Nisay | @heng-nisay | Random Forest | [Notebook](notebooks/02_nisay_random_forest.ipynb) | EDA, model comparison, shared model template, documentation |
| Cheam Kimhong | @k1mh | Gaussian Naive Bayes | [Notebook](notebooks/02_kimhong_gaussian_nb.ipynb) | Data collection, data cleaning and feature engineering |
| Lim Ingi | @ingi11 | Decision Tree | [Notebook](notebooks/02_ingi_decision_tree.ipynb) | EDA and application development |
| Iv Meytan | @mey-ui | Logistic Regression | [Notebook](notebooks/02_meytan_logistic_regression.ipynb) | Model comparison and presentation slides |
| Hong Sindy | @sindyyy265 | K-Nearest Neighbors | [Notebook](notebooks/02_sindy_knn.ipynb) | Project pipeline and technology presentation |
| Sarun Yohana | @hana333322 | Support Vector Machine | [Notebook](notebooks/02_yohana_svm.ipynb) | Exporting and verifying shared training and testing datasets, presentation slides |

All members used the same dataset, preprocessing approach and evaluation metrics to ensure consistent model comparison.


## 10. Limitations and Future Improvements

### 10.1 Limitations

- **Synthetic data:** The dataset may not accurately represent real recruitment decisions.
- **Limited features:** The dataset does not include detailed resume content or specific job requirements.
- **Class imbalance:** There are more shortlisted candidates than non-shortlisted candidates.
- **Training time:** Models were trained on different computers, which may affect the fairness of the training time comparison.
- **Fairness:** Model fairness and potential bias across different groups of job seekers have not been evaluated.

### 10.2 Future Improvements

- Collect real user data with appropriate consent once PickMe becomes available to users.
- Include more relevant features, such as job-specific skills, certifications and relevant work experience.
- Explore Natural Language Processing (NLP) to analyse resume content and compare it with job descriptions.
- Reevaluate all six models using real-world data.
- Compare model training and prediction times using the same computing environment.
- Evaluate model fairness and potential bias before integrating it into the actual PickMe platform.


## 11. References

### 11.1 Academic References

- Burkov, A. (2020). *Machine Learning Engineering*.

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning: with Applications in Python*. Springer. [Website](https://www.statlearning.com/)

- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth International Group.

- Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324)

- Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. *Machine Learning, 20*, 273–297. [DOI](https://doi.org/10.1007/BF00994018)

- Raghavan, M., Barocas, S., Kleinberg, J., & Levy, K. (2020). Mitigating Bias in Algorithmic Hiring: Evaluating Claims and Practices. [DOI](https://doi.org/10.1145/3351095.3372828)

### 11.2 Dataset

- Kaggle. [AI-Driven Resume Screening Dataset](https://www.kaggle.com/datasets/sonalshinde123/ai-driven-resume-screening-dataset)

### 11.3 Algorithm References

- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Scikit-learn: DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [Scikit-learn: Gaussian Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Scikit-learn: RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [Scikit-learn: KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [Scikit-learn: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [GeeksforGeeks: Support Vector Machine Algorithm](https://www.geeksforgeeks.org/machine-learning/support-vector-machine-algorithm/)

### 11.4 Technical Documentation

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)



## 12. AI Assistance

Our team used AI tools to support the development and learning process throughout this project.

| AI Tool | Purpose |
|---|---|
| ChatGPT | Code assistance, debugging, understanding machine learning concepts, interpreting results and documentation |
| Claude | Code assistance, reviewing model results and improving explanations |
| Gemini | Technical assistance and understanding machine learning concepts |
| OpenCode | Coding assistance and debugging |

AI tools were used as supporting resources throughout the project. Team members are responsible for reviewing the generated content, understanding their own implementations and verifying the results.

The final model recommendation was based on the experimental results and team discussion.

