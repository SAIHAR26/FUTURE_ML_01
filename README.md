🚀 Sales Forecasting using Machine Learning
This project focuses on predicting future sales using historical business data. The goal is to understand sales patterns and build a machine learning model to generate predictions.

📊 Project Overview
Initially, a basic model was built using raw transaction-level data with limited features (Month and Year). This approach resulted in a simple prediction model but lacked strong accuracy due to insufficient contextual information.
To improve the model, the dataset was transformed into a time-based structure by aggregating daily sales. This helped in capturing temporal patterns more effectively.

⚙️ Steps Performed

Data loading and exploration using Pandas
Data cleaning and preprocessing
Conversion of date column to datetime format
Feature engineering (Month, Year, Day, Weekday)
Aggregation of sales data by date
Model training using Linear Regression
Model evaluation using Mean Absolute Error (MAE)
Visualization of actual vs predicted sales

📈 Results

Initial Model (basic features):
MAE ≈ 258

Improved Model (with feature engineering):
MAE ≈ 249

Although the MAE increased in the final model, it reflects a more realistic prediction scenario since daily sales values are significantly higher than individual transaction values.

🧠 Key Learnings

Data representation has a major impact on model performance
Simple models can perform well with proper feature engineering
Aggregating data can improve pattern recognition in time-based problems
Evaluation metrics must be interpreted in context of the data

🛠️ Technologies Used

Python
Pandas
NumPy
Matplotlib
Scikit-learn

📌 Conclusion
This project demonstrates the end-to-end workflow of a machine learning problem, including data preprocessing, model building, evaluation, and improvement. It highlights the importance of choosing the right data representation for better predictions.

