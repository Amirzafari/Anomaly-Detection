# 🔍 Anomaly Detection with Autoencoder (Python)

This project demonstrates how to use a **deep learning Autoencoder** to detect anomalies in time-series data.  
The dataset used here is a CSV file (`elb_request_count_8c0756.csv`) containing numerical values (such as request counts).  

---

## ✨ Features
- Data preprocessing with **pandas** and **scikit-learn**  
- Standardization of input values  
- Building an **Autoencoder** with Keras (encoder + bottleneck + decoder)  
- Training the model to reconstruct input values  
- Computing **reconstruction error** for each data point  
- Detecting anomalies based on a threshold (95th percentile)  
- Visualizing results with **matplotlib** (showing anomalies in red)  

---

## 🛠 Requirements
Make sure you have these libraries installed:
```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
```

---

## 🚀 How to Run
1. Place your dataset (e.g., `elb_request_count_8c0756.csv`) in the project directory.  
2. Run the script:
```bash
python encode.py
```
3. The program will:
   - Train an autoencoder on your data  
   - Compute anomaly scores  
   - Plot the original values and mark anomalies  

---

## 📊 Output
- A chart will be displayed showing:
  - **Blue line:** Original data values  
  - **Red X markers:** Detected anomalies  

---

## 📂 File
- `encode.py` → Main script containing the anomaly detection pipeline  

---

## 👤 Author
**Amir Mohammad Zafari**
