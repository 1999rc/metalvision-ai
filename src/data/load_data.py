import pandas as pd 

def load_metal_data(csv_path,metal_name):
    df=pd.read_csv(csv_path)
    df=df[df['metal']== metal_name].copy()
    df['date']=pd.to_datetime(df['date'])
    df=df.sort_values('date')
    return df['price_per_kg'].values.reshape(-1,1)
