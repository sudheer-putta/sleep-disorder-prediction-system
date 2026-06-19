# Sleep Disorder Prediction using Machine Learning

This project aims to predict sleep disorders using machine learning techniques based on various lifestyle and medical factors. The application is built using Streamlit, providing an interactive interface for users to explore the data, visualizations, and model predictions.

## Project Structure

```
sleep-disorder-streamlit
├── app.py                     # Main entry point for the Streamlit application
├── requirements.txt           # List of dependencies for the project
├── README.md                  # Documentation for the project
├── data                       # Directory containing the dataset
│   └── Sleep_health_and_lifestyle_dataset.csv
├── notebooks                  # Directory containing Jupyter notebooks
│   └── SleepDisorder.ipynb
├── src                        # Source code for data loading, preprocessing, modeling, and visualization
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── visualization.py
│   └── utils.py
├── .streamlit                 # Configuration for Streamlit application
│   └── config.toml
└── tests                      # Directory containing unit tests for the application
    └── test_app.py
```

## Installation

To set up the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd sleep-disorder-streamlit
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Running the Application

To run the Streamlit application, use the following command:
```
streamlit run app.py
```

This will start the application in your default web browser, allowing you to interact with the data and visualizations.

## Features

- Data loading and preprocessing
- Exploratory data analysis with visualizations
- Machine learning model training and evaluation
- Interactive interface for users to explore predictions and insights

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License - see the LICENSE file for details.