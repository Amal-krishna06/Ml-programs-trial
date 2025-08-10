import joblib
import numpy as np
model = joblib.load("wine_model.pkl")
print(model.predict(np.array([[  8,4.3,0.72,15.3]])))