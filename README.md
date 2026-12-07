# 🎬 CineMatch — Movie Recommender (MovieLens 25M)

A collaborative-filtering movie recommender trained on the **MovieLens 25M** dataset, served through a Streamlit app.

## How it works
1. **Download** – `notebooks/01_download_data.py` fetches MovieLens 25M (ratings + movies).
2. **EDA** – `notebooks/02_eda.py` explores rating distributions and popularity.
3. **Train** – `notebooks/03_svd_train.py` trains an **SVD** matrix-factorisation model (Surprise; 100 factors, 20 epochs) on an 80/20 split and compares RMSE against user–user and item–item KNN baselines.
4. **App** – `app/app.py` serves personalised recommendations. On first run it downloads the data and trains the model automatically (~3 min).

## Run it
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Stack
Python · pandas · NumPy · scikit-surprise · matplotlib / seaborn · Streamlit

## Project structure
```
app/         Streamlit app + first-run setup
notebooks/   download → EDA → SVD training scripts
```
Data and trained models are generated locally and are not committed.
