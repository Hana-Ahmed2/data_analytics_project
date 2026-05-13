# Data Analytics Project

A comprehensive data analytics application for diabetes prediction and analysis using machine learning.

## 📁 Project Structure

```
data_analytics_project/
├── home.py                 # Main application entry point
├── requirements.txt        # Project dependencies
├── data/
│   └── diabetes.csv       # Diabetes dataset
├── model/
│   ├── diabetes2.ipynb    # Jupyter notebook with model training and analysis
│   └── depi_xgb.pkl       # Trained XGBoost model
└── pages/
    ├── analysis.py        # Data analysis page
    ├── input_form.py      # User input form page
    └── prediction.py      # Prediction page
```

## 🎯 Features

- **Data Analysis**: Explore and visualize the diabetes dataset
- **Interactive Forms**: User-friendly input interface for entering patient data
- **ML Predictions**: Predict diabetes risk using a trained XGBoost model
- **Jupyter Notebook**: Complete model training and EDA workflow

## 📋 Requirements

See `requirements.txt` for all dependencies. Key packages include:
- Streamlit (for web interface)
- Pandas (data manipulation)
- Scikit-learn (machine learning)
- XGBoost (gradient boosting model)
- Matplotlib/Seaborn (visualization)

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Hana-Ahmed2/data_analytics_project.git
cd data_analytics_project
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run home.py
```

The application will open in your default browser at `http://localhost:8501`

## 📊 Dataset

The project uses a diabetes dataset containing various health metrics and features:
- Located in `data/diabetes.csv`
- Used for training the prediction model
- Analyzed and visualized in the Jupyter notebook

## 🤖 Machine Learning Model

- **Model Type**: XGBoost (Gradient Boosting)
- **File**: `model/depi_xgb.pkl`
- **Purpose**: Predict the likelihood of diabetes based on health parameters
- **Training**: See `model/diabetes2.ipynb` for the complete training pipeline

## 📝 Pages

### Home (`home.py`)
Main application entry point with navigation

### Analysis (`pages/analysis.py`)
- Data exploration and visualization
- Statistical summaries
- Feature correlations

### Input Form (`pages/input_form.py`)
- User-friendly interface to enter patient data
- Input validation
- Data submission for predictions

### Prediction (`pages/prediction.py`)
- Uses the trained model to make predictions
- Displays prediction results
- Shows confidence/probability scores

## 👨‍💻 Author

Hana Ahmed

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues and pull requests.

---

**Note**: This project is for educational and demonstration purposes. Always consult healthcare professionals for medical advice.
