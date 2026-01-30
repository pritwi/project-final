# Startup Scheme Eligibility Prediction (India)

This project predicts eligibility for Indian government startup/MSME schemes using machine learning and provides an interactive Streamlit dashboard.


Project Structure :
    
    code      >> project_main.ipynb
    dataset   >> data_m2.csv
    streamlit >> app.py


## Features
- Synthetic dataset generation
- Missing value & outlier handling
- Eligibility prediction (classification)
- Exploratory Data Analysis (EDA)
- Interactive Streamlit dashboard
- Business insights & scheme analysis

Check out the following steps :

1. Raw data is data_m2.csv containing missing data, outliers, mixed datatypes, etc


2. The main code is in project_main.ipynb

    i.   Pre-processing : deals with outliers, missing data, mixed datatypes
    ii.  Data Exploration, Visualization and other key insights
    iii. Model Creation : RandomforestClassifier is used for model creation and prediction 
    iv.  Hyperparameter Tuning : To improve on performance and chosing best set of parameters for RandomforestClassifier
         GridSearchCV is used for Tuning
    v.   Evaluation : Model evaluated with recall score, f1 score, precision score and accuracy score
         Recall is of primary importance since False Negatives are important in eligibility problems
    vi.  Full preprocessed clean data is saved as cleaned_data,csv


3. The streamlit code for frontend is in app.py
