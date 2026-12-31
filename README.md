# Phone Resale Price Predictor

Streamlit app that estimates a used phone's resale price in rupees.

## Inputs
Brand, model, RAM, storage, condition, battery health, age and original price.

## Model
- Random forest (100 trees) trained on `used_phone.csv` (5,000 rows)
- The app trains the model when it first starts, so no model file is needed
- Exploration and training are in `phone_price_predictor.ipynb`

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
