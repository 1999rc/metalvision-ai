import numpy as np 
from sklearn.preprocessing import MinMaxScaler
from src.data.load_data import load_metal_data
from src.models.lstm_model import build_lstm 

def create_sequences(data,window=3):
    X,y=[],[] 
    for i in range(len(data)-window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X),np.array(y)
prices=load_metal_data('data/raw/metal_price.csv','copper')

scaler=MinMaxScaler()
price_scaled=scaler.fit_transform(prices)

X,y=create_sequences(price_scaled)

model=build_lstm((X.shape[1],1))
model.fit(X,y,epochs=50,verbose=1)

model.save('models/copper_lstm.h5')
print('\😁 Copper price model trained & saved')