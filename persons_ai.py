import joblib
import numpy as np
model = joblib.load("Weight_model.pkl")
print(model.predict(np.array([[45,1,2,186]])))