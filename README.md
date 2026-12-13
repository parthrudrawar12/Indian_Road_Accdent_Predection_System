# 🚦 Road Accident Severity Prediction System

A machine-learning project that predicts how severe a reported road accident is likely to be — **Slight Injury, Serious Injury or Fatal injury** — and a **Streamlit web app (GUI)** that lets anyone enter accident details and get an instant prediction.

> **Dataset note:** the data (`Road.csv`) is the public *Addis Ababa (Ethiopia) road traffic accident* dataset, collected from sub-city police records (2017-2020): 12,316 accidents, 32 columns. It is **not** Indian data. The same notebook can be re-run on an Indian accident dataset with similar columns.

---
# Dowload DataSet From Kaggale :- https://www.kaggle.com/datasets/s3programmer/road-accident-severity-in-india
## ✨ Features

- Clean end-to-end notebook: data cleaning → EDA → model comparison → tuning → evaluation → saving the model
- Answers 10 business questions (time of day, weather, road type, vehicle type, driver age, fatal-accident factors, …)
- Single scikit-learn `Pipeline` (imputation + one-hot encoding + LightGBM), so the GUI only needs the raw inputs
- Handles the heavy class imbalance with tuned decision weights instead of SMOTE
- Modern Streamlit GUI: hero banner, 4 input tabs, ready-made example cases, colour-coded result card and probability bars

---

## 📁 Project structure

```
files/
├── Indian_Road_Accident_Prediction_Improved.ipynb   # full analysis + model training
├── Road.csv                                         # dataset (needed to re-run the notebook)
├── road_accident_model.joblib                       # saved model bundle (pipeline + class weights + columns)
├── model_options.json                               # dropdown values and numeric ranges for the GUI
├── app.py                                           # Streamlit GUI
├── banner.jpg                                       # optional banner image for the GUI
├── requirements.txt                                 # Python packages
└── README.md
```

---

## 🛠️ Used All Tools in This Project

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · LightGBM · Joblib · Streamlit

---

## 🚀 How to run

**1. Install the packages**

```bash
pip install -r requirements.txt
```

**2. (Optional) Re-train the model**

Open `Indian_Road_Accident_Prediction_Improved.ipynb` in Jupyter / VS Code, keep `Road.csv` in the same folder and run all cells. It creates fresh `road_accident_model.joblib` and `model_options.json` files.

**3. Start the GUI**

```bash
cd path/to/files
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

**4. (Optional) Add your banner image**

Save an image as `banner.jpg` (or `.png` / `.webp`) in the same folder as `app.py`, or upload it from the sidebar of the app. A wide image (about 1600×500) looks best.

---

## 🧠 How the model works

| Step | What is done |
|---|---|
| Cleaning | Trim spaces, unify `unknown` / `Unknown`, fix broken labels and numeric codes, convert `Time` to `Hour` |
| Leakage removal | Dropped columns only known **after** the accident (casualty class, casualty severity, casualty age/sex, …) |
| Features | 24 inputs: 21 categorical + 3 numeric (`Hour`, vehicles involved, casualties) |
| Preprocessing | Missing → `"Missing"`, one-hot encoding, all inside one `Pipeline` |
| Model | LightGBM, compared with Dummy, Logistic Regression and Random Forest using 5-fold cross-validation |
| Imbalance | 85% of accidents are "Slight", so class weights are tuned on out-of-fold predictions (no test data used) |
| Deployment | Final model refit on all data and saved with `joblib` |

---

## 📊 Results (held-out test set, 2,464 accidents)

| | Always "Slight" baseline | Final model |
|---|---|---|
| Accuracy | 84.6% | 79.7% |
| **Balanced accuracy** | 33.3% | **49.8%** |
| **Macro-F1** | 0.305 | **0.494** |
| Recall — Serious injury | 0% | **28%** |
| Recall — Fatal injury | 0% | **32%** |

**How to read this:** because 84.6% of accidents are "Slight", a model that always says "Slight" already has 84.6% accuracy but never detects a serious or fatal accident. The final model gives up some raw accuracy to catch roughly one in three Serious/Fatal accidents, which is the more useful behaviour for road safety. With only details known at report time, this dataset has a weak signal about severity, so accuracy cannot honestly go much higher.

---

## 🖥️ GUI inputs

The app asks for 24 details, grouped in four tabs:

- **Driver:** age band, sex, education, relation to vehicle, driving experience
- **Vehicle:** type, owner, service years, defect, vehicle movement
- **Road & environment:** area, lanes/medians, road alignment, junction type, surface type and condition, light, weather
- **Accident details:** day, hour, collision type, vehicles involved, casualties, cause of accident

Use the **Load typical day case** and **Load high-risk night case** buttons to fill the form instantly.

---

## 🧰 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'lightgbm'` | `pip install lightgbm` |
| Error or warning while loading the `.joblib` file (version mismatch) | Run `pip install -r requirements.txt`, or re-run the notebook to create a new model with your versions |
| `FileNotFoundError` for `road_accident_model.joblib` | Keep `app.py`, `road_accident_model.joblib` and `model_options.json` in the same folder and start the app from that folder |
| Banner image not showing | Name it exactly `banner.jpg` (check Windows is not hiding a double `.jpg.jpg`), put it next to `app.py`, then press `R` in the browser |

---

## ⚠️ Limitations

- Trained on **Addis Ababa (Ethiopia)** data, so predictions do not represent Indian roads.
- Predictions are risk estimates for decision support, not certainties.
- Only 158 fatal accidents exist in the dataset (31 in the test set), so Fatal-class numbers are noisy.

## 🔮 Future improvements

- Retrain on an Indian road-accident dataset (for example MoRTH / data.gov.in)
- Add features such as speed limit, vehicle speed, helmet / seat-belt use and location coordinates
- Add model explanations (SHAP) and a map view for high-risk areas
- Deploy the app on Streamlit Community Cloud

## 👤 Author

**Parth Rudrawar** — Data Science fresher
GitHub: [parthrudrawar](https://github.com/parthrudrawar) · 
LinkedIn: [parth-rudrawar](https://www.linkedin.com/in/parth-rudrawar-4ba046360)
