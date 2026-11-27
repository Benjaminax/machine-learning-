# Deploy on Streamlit Community Cloud
1. Push this folder (app.py, ml_utils.py, model.joblib, requirements.txt) to a GitHub repo.
2. At share.streamlit.io choose the repo, main file `app.py`, and deploy.
3. If the cloud scikit-learn version differs from requirements.txt, run the notebook again there (it regenerates model.joblib) and commit the new file.
Local test: `pip install -r requirements.txt && streamlit run app.py`
