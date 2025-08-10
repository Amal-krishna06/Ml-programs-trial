import pandas as pd
import sklearn.neighbors as ng
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib
import math
mydata=pd.read_csv("Iris.csv")
x=mydata[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]]
y=mydata[["Species"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3)
knn_iris_model=ng.KNeighborsClassifier(n_neighbors=5)
knn_iris_model.fit(x_train,y_train)

print("training has completed")
joblib.dump(knn_iris_model,'knn_iris_model.pkl')
test_result=knn_iris_model.predict(x_test)
print("Accuracy score",accuracy_score(y_test,test_result)*100)
print(round(accuracy_score(y_test,test_result)*100),2)