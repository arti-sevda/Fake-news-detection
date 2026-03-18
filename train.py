import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

## Load data
fake=pd.read_csv("Fake.csv")
true=pd.read_csv("True.csv")

fake['label']=0
true['label']=1

## Combining the dataset
data=pd.concat([fake,true])
data=data.sample(frac=1,random_state=42)

X=data["text"]
Y=data["label"]

## Converting text into numbers
vectorizer=TfidfVectorizer(stop_words='english',max_df=0.7)
X=vectorizer.fit_transform(X)

## Split the data
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2)

## Train the model
model=PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train,Y_train)

## Predictions
Y_pred=model.predict(X_test)

## Check the accuracy score
accuracy=accuracy_score(Y_test,Y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

## Confusion Matrix
cm=confusion_matrix(Y_test,Y_pred)
print("\n Confusion Matrix:")
print(cm)

## Save the model
pickle.dump(cm,open("confusion_matrix.pkl","wb"))
pickle.dump(model,open("model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))

print("Model is trained and saved")