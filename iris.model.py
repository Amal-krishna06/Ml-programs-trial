import joblib
knn_model = joblib.load("iris_model.pkl")
print(knn_model.predict([[4.6,3.4,1.4,0.3]]))