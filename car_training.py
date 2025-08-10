import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib



mydata=pd.read_csv("car_data.csv")

Brand_enc=LabelEncoder()
FuelType_enc=LabelEncoder()
print("mydata")


mydata["Brand_enc"]=Brand_enc.fit_transform(mydata[["Brand"]])
mydata["FuelType_enc"]=FuelType_enc.fit_transform(mydata[["FuelType"]])
x=mydata[["Year","Brand_enc","FuelType_enc","Mileage"]]
y=mydata[["Price"]]



x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

model=Sequential()
model.add(Dense(10,activation='relu',input_shape=(4,) ))
model.add((Dense(10,activation='relu')))
model.add(Dense(10,activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam',loss='mse')
model.fit(x_train,y_train,epochs=100)

joblib.dump(model,"Car_model.pkl")
print("Training is completed")

test_result=model.predict(x_test)