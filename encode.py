import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

df = pd.read_csv("elb_request_count_8c0756.csv")
df.dropna(inplace=True)

if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'])

scaler = StandardScaler()
df['value_scaled'] = scaler.fit_transform(df[['value']])

X = df[['value_scaled']].values 

input_dim = X.shape[1]  
input_layer = Input(shape=(input_dim,))

encoder = Dense(4, activation='relu')(input_layer)
encoder = Dense(2, activation='relu')(encoder)
bottleneck = Dense(1, activation='relu')(encoder) 

decoder = Dense(2, activation='relu')(bottleneck)
decoder = Dense(4, activation='relu')(decoder)
output_layer = Dense(input_dim, activation='linear')(decoder)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
autoencoder.summary()

history = autoencoder.fit(X, X, 
                          epochs=50, 
                          batch_size=32, 
                          validation_split=0.2, 
                          shuffle=True, 
                          verbose=1)

X_pred = autoencoder.predict(X)
reconstruction_error = np.mean(np.square(X - X_pred), axis=1)
df['reconstruction_error'] = reconstruction_error

threshold = np.quantile(reconstruction_error, 0.95)
df['anomaly'] = df['reconstruction_error'] > threshold
df['anomaly'] = df['anomaly'].astype(int)

# 5. نمایش نتایج روی نمودار
plt.figure(figsize=(12, 6))

if 'timestamp' in df.columns:
    plt.plot(df['timestamp'], df['value'], label='داده‌ها', color='blue', zorder=1)
    plt.scatter(df[df['anomaly'] == 1]['timestamp'], df[df['anomaly'] == 1]['value'], 
                color='red', label='ناهنجاری', marker='x', s=100, edgecolors='black', linewidth=2, zorder=2)
    plt.xlabel('زمان')
else:
    plt.plot(df.index, df['value'], label='داده‌ها', color='blue', zorder=1)
    plt.scatter(df[df['anomaly'] == 1].index, df[df['anomaly'] == 1]['value'], 
                color='red', label='ناهنجاری', marker='x', s=100, edgecolors='black', linewidth=2, zorder=2)
    plt.xlabel('اندیس')

plt.ylabel('مقدار')
plt.title('تشخیص ناهنجاری با Autoencoder')
plt.legend()
plt.show()
