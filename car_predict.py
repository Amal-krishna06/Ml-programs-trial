import joblib
import numpy as np
model = joblib.load("car_model.pkl")
print(model.predict(np.array([[2021,1,2,15.8]])))