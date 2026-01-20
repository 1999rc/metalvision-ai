import argparse 
import numpy as np 
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model 

from src.data.load_data import load_metal_data 

Window=3 

def forecast_prices(csv_path,metal,days):
    prices=load_metal_data(csv_path,metal)

    scaler=MinMaxScaler()
    prices_scaled=scaler.fit_transform(prices)

    model=load_model(f'models/{metal}_lstm.h5')

    window=prices_scaled[-Window:].reshape(1,Window,1)
    forecast=[]

    for i in range(days):
        pred_scaled=model.predict(window,verbose=0)
        pred=scaler.inverse_transform(pred_scaled)[0][0]
        forecast.append(pred)

        window=np.append(window[:,1:,:],[[[pred_scaled[0][0]]]],axis=1)
    return forecast 
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--metal',required=True)
    parser.add_argument('--days',type=int,default=7)
    args=parser.parse_args()

    future=forecast_prices('data/raw/metal_price.csv',args.metal,args.days)

    print(f'\n😁 {args.days}-Day Forecast for {args.metal.upper()}:')
    for i,price in enumerate(future,1):
        print(f'Day {i}:$ {price:.2f}/kg')