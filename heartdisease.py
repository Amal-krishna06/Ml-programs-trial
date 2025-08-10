import pandas as pd
import sklearn.neighbors as ng

mydata=pd.read_csv("heart.csv")
print(mydata)

x = mydata[['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']]

y = mydata[['target']]
model=ng.KNeighborsClassifier(n_neighbors=3)


model.fit(x,y)
result=model.predict([[58,0,0,100,248,0,0,122,0,1,1,0,2]])
if (result[0])==1:
    print("heart disease is likely")
else:
    print("heart disease not likely")
