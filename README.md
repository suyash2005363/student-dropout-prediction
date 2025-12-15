#  Student Dropout Prediction using Graph Neural Networks (GNN)

This project predicts whether a student is likely to **Dropout**, **Continue Enrollment**, or **Graduate** using a **Graph Attention Network (GAT)**.  
It combines **machine learning, deep learning, and graph-based modeling** with an interactive **Streamlit web application**.

---

##  Project Overview

Student dropout is a major challenge in higher education. This system analyzes **academic performance, attendance, socio-economic factors, and external indicators** to intelligently predict student outcomes.

Unlike traditional ML models, this project uses a **Graph Neural Network (GNN)** to capture complex relationships between student features.

---

## Model Used

- **Graph Attention Network (GAT)**
- Framework: **PyTorch + PyTorch Geometric**
- Output Classes:
  -  Dropout  
  -  Enrolled  
  -  Graduate  

---

##  Tech Stack

###  Machine Learning & Deep Learning
- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- Joblib

###  Web Application
- Streamlit
- Plotly (for interactive visualizations)

###  Model & Preprocessing
- Feature Scaling using `StandardScaler`
- One-Hot Encoding
- Trained GNN model (`.pth`)

---

##  Project Structure
── prediction.py # Streamlit application
── Student dropout prediction using gnn.ipynb # Model training notebook
── gnn_model_dropout.pth # Trained GNN model
── scaler.gz # Saved scaler
── model_columns.pkl # Feature alignment file
── README.md # Project documentation

