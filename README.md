# 🦎 ReptileAI — Predictive Analytics Dashboard

A production-grade, SaaS-level ML dashboard for reptile species classification.
Built from the research paper **"Reptile Classification using Machine Learning Technique"** (Group-50).

---

## 🚀 Quick Start

### 1. Clone / unzip the project
```bash
cd reptile_ai_dashboard
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 📁 Project Structure

```
reptile_ai_dashboard/
├── app.py                        # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Dataset generation + live weather API
│   ├── preprocessing.py          # Encoding, scaling, train/test split
│   ├── feature_engineering.py    # Derived features + insights engine
│   ├── train_models.py           # 5 ML models + cross-validation
│   ├── predict.py                # Single + batch inference
│   └── evaluate.py               # Metrics, confusion matrix, ROC curves
├── models/                       # Saved model files (auto-created)
├── data/                         # Place custom datasets here
├── assets/                       # Static assets
├── requirements.txt
└── README.md
```

---

## 🎯 Features

### 📊 Dashboard Tab
- KPI cards: specimen count, species count, best accuracy, venomous rate
- Interactive species distribution bar chart
- Habitat temperature comparison
- Pearson correlation heatmap
- Body length box plots per species
- Habitat type pie chart + activity pattern breakdown
- CSV export

### 🔮 Prediction Tab
- Form-based input for 15+ morphological & environmental features
- Real-time species prediction with confidence score
- Animated gauge chart
- Top-3 probability bars
- Venomous species safety alert
- Model selector (choose from all trained models)

### 💡 Insights Tab
- 7 auto-generated AI insights using statistical analysis + feature importance
- Species cluster scatter plot (temp × humidity)
- Full statistical summary table per species

### 🌡️ Live Data Tab
- Live weather via OpenWeatherMap API (or realistic simulation)
- 24-hour temperature + humidity trend chart
- Active species indicator based on current temperature
- Auto-refresh toggle

### 🏆 Model Performance Tab
- Comparison table: 5 models × 4 metrics
- Cross-validation accuracy bar chart with error bars
- Confusion matrix heatmap (10 × 10)
- Feature importance (top 12 features)
- Per-class precision/recall/F1 chart
- ROC curves (one-vs-rest, all species)

### 📈 Forecasting Tab
- 7–90 day species sighting forecast
- Historical + moving average + forecast + confidence interval
- Monthly sighting heatmap
- Forecast CSV download

---

## 🤖 Models Trained

| Model | Type |
|-------|------|
| Logistic Regression | Linear baseline |
| Random Forest | Ensemble (bagging) |
| XGBoost | Gradient boosting |
| LightGBM | Fast gradient boosting |
| Gradient Boosting | Sklearn GBM |

All models use **5-fold stratified cross-validation** and are auto-compared.
The best model is auto-selected and highlighted throughout the UI.

---

## 🌐 Live Weather Setup

1. Get a free API key from [openweathermap.org](https://openweathermap.org/api)
2. Enter your city name in the sidebar
3. Paste your API key into the sidebar field
4. Data updates every 5 minutes (cached)

Without an API key, the app uses realistic simulated weather data.

---

## 📦 Key Dependencies

```
streamlit          — UI framework
scikit-learn       — ML models + metrics
xgboost            — XGBoost classifier
lightgbm           — LightGBM classifier
plotly             — Interactive charts
pandas / numpy     — Data handling
requests           — Weather API
```

---

## 🧬 Dataset

The synthetic dataset mirrors the paper's confusion matrix structure:
- **10 species**: Chameleon, Crocodile/Alligator, Frog, Gecko, Iguana,
  Lizard, Salamander, Snake, Toad, Turtle/Tortoise
- **15+ features** per specimen: body length, weight, habitat temp, scale texture,
  color pattern, habitat type, tail ratio, venomous flag, etc.
- **2,500 specimens** by default (configurable in sidebar)

---

## ⚡ Performance Tips

- First load trains all 5 models — takes ~20–40 seconds
- After first load, everything is cached (`@st.cache_resource`)
- Reduce sidebar "Training samples" to 500–1000 for faster startup
- Use GPU-enabled environment for neural network extensions

---

## 📄 Reference

> Group-50, *"Reptile Classification using Machine Learning Technique"*, 2024.
> Uses CNN, SVM, and ensemble methods for herpetological species identification.
> Test Accuracy reported: **82.46%**

---

## 🛠️ Extending the App

- **Add neural network**: integrate Keras/PyTorch model in `train_models.py`
- **Real image upload**: add `st.file_uploader` + OpenCV preprocessing
- **Prophet forecasting**: replace moving-average forecast with `prophet`
- **Docker deploy**: `docker build -t reptileai . && docker run -p 8501:8501 reptileai`
