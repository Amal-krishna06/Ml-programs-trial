import joblib
import numpy as np
model = joblib.load("Weight_model.pkl")
print(model.predict(np.array([[22,1,2,75]])))