# AI-Based Student Performance Prediction System

**Class XII Artificial Intelligence Project | 2026–27**  
**Student:** Altab Husain | **Roll No.:** 08 | **School:** K.V. BHEL  
**Submitted to:** Mr Rakesh Singh

## Run the project
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Start the application:
   `streamlit run app.py`
5. Open the local address shown by Streamlit in your browser.

## Dataset
The application attempts to download the UCI Student Performance Mathematics dataset
(dataset ID 320) on first run. If internet access is unavailable, it creates a clearly
labelled synthetic demonstration dataset. Synthetic data is only a fallback to show
that the application runs; do not describe it as real observations.

UCI source: https://archive.ics.uci.edu/dataset/320/student-performance

## Model
RandomForestRegressor predicts G3 (final grade, 0–20) from G1, G2, studytime,
failures, absences, schoolsup, famsup, paid, activities and health. A fixed 80/20
train/test split is used. The app displays MAE, RMSE and R² on the held-out test set.

## Important limitations
The UCI records are from two Portuguese schools. The model is educational only,
and estimates are not guaranteed. G1 and G2 are earlier-period grades, so the
application assumes they are available before the final grade is issued.
