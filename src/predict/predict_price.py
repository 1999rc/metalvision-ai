import argparse
import numpy as np 
from tensorflow.keras.models import load_model 
from sklearn.preprocessing import MinMaxScaler 
from src.data.load_data import load_metal_data 

Window=3 

def predict_next_price(csv_path,metal):
    prices=load_metal_data(csv_path,metal)

    scaler=MinMaxScaler()
    price_scaled=scaler.fit_transform(prices)
    last_window=price_scaled[-Window:].reshape(1,Window,1)

    model=load_model(f'models/{metal}_lstm.h5')

    pred_scaled=model.predict(last_window)
    prediction=scaler.inverse_transform(pred_scaled)

    return float(prediction[0][0])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--metal',required=True)
    args=parser.parse_args()
    price=predict_next_price('data/raw/metal_price.csv',args.metal )
    print(f'Predicted next price:${args.metal}:price: {price:.2f}/kg')