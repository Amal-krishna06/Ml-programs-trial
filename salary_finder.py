import pandas as pd
import matplotlib.pyplot as pt
from sklearn.preprocessing import LabelEncoder
import sklearn.linear_model as lr
mydata=pd.read_csv("salary.csv")
x=mydata[["education_qualification"]]
y=mydata[["salary"]]
le=LabelEncoder()
mydata["new_education"]=le.fit_transform(mydata["education_qualification"])
x_new=mydata[["new_education"]]
model=lr.LinearRegression()
model.fit(x_new,y)
print(model.predict([[0]]))