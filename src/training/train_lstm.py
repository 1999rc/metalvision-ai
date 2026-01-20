import os 
import numpy as np 
from sklearn.preprocessing import MinMaxScaler

from src.data.load_data import load_metal_data 
from src.models.lstm_model import build_lstm 

Window=3 
Epochs=50 

os.makedirs('models',exist_ok=True)

def create_sequences(data,window=3):
    X,y=[],[]
    for i in range(len(data)-window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X),np.array(y)

def train_metal(csv_path,metal):
    print(f'😁 Training model for {metal}')

    prices=load_metal_data(csv_path,metal)

    scaler=MinMaxScaler()
    prices_scaled=scaler.fit_transform(prices)

    X,y=create_sequences(prices_scaled,Window)
    X=X.reshape(X.shape[0],X.shape[1],1)

    model=build_lstm((Window,1))
    model.fit(X,y,epochs=Epochs,verbose=1)

    model.save(f'models/{metal}_lstm.h5')
    print(f'Saved models/{metal}_lastm.h5\n')

if __name__=='__main__':
    metals=['copper','steel','brass','iron','aluminium']
    for m in metals:
        train_metal('data/raw/metal_price.csv',m)

