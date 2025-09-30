# 📈 Time Series Stock Forecasting (GRU + Keras Tuner)

This project demonstrates **stock price forecasting** using a **stacked GRU (Gated Recurrent Unit)** neural network.  
It includes **hyperparameter tuning with Keras Tuner**, error analysis, and **multi-step future predictions** with confidence intervals.

---

## 🚀 Features
- ✅ Data loading from **CSV (`stock_prices.csv`)** or Yahoo Finance  
- ✅ **Feature scaling** using `MinMaxScaler`  
- ✅ **Sequence generation** for time series forecasting  
- ✅ **Hyperparameter optimization** with **Keras Tuner**  
- ✅ Stacked **GRU model with Dropout regularization**  
- ✅ Evaluation with **RMSE, confusion-like matrix, and error CSV**  
- ✅ **Future forecasting (next 30 days)** with **confidence bands**  
- ✅ Visualization of **train, test, and future predictions**  

---

## 🛠️ Installation
Clone the repo and install dependencies:


📊 Usage
1. Prepare Data

Place your stock_prices.csv inside data/.

Must contain a Close column (historical closing prices).

2. Train Model

This will:

Tune hyperparameters with Keras Tuner

Train the best GRU model

Save the model to model/gru_stock_model.keras

Generate evaluation results and plots

3. Outputs

📄 results/predictions.csv → Actual vs Predicted on test set

📄 results/errors.csv → Error analysis

📄 results/confusion_matrix.csv → Binned prediction matrix

📄 results/future_predictions.csv → Next 30-day forecast

Plots:

Training vs Test vs Future predictions

Heatmap of binned confusion matrix

Forecast graph with confidence intervals (±RMSE)

🔬 Example Forecast Plot

Blue → Historical close prices

Green → Test predictions

Red → 30-day forecast

Shaded Red Area → Confidence interval (±RMSE)

Black Dashed Line → Forecast start

⚡ Future Improvements

Add Monte Carlo Dropout for multiple forecast scenarios

Support multivariate forecasting (Open, High, Low, Volume, etc.)

Deploy model as a Flask/FastAPI service for real-time predictions

📜 License

License. Free to use and modify.