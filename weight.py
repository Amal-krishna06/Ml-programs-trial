import joblib
Iris_model=joblib.load("Weight_model.pkl")
result=Iris_model.predict([[30,0,1,160]])
print("THE RESULT=",result[0])