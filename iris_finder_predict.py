import pandas as pd
import sklearn.neighbors as ng
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
import math
from sklearn.metrics import accuracy_score

mydata=pd.read_csv("iris.csv")


x=mydata[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]]
y=mydata[["Species"]]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)


model= ng.KNeighborsClassifier(n_neighbors=5)
model.fit(x_train, y_train)

print("training has been completed")

joblib.dump(model, "iris_model.pkl")
test_result=model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, test_result)*100)