import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import pickle




#reading dataset
data=pd.read_csv("spam.csv")

#input and output
X=data["message"]
Y=data["label"]

#text to numbers
vectorizer = CountVectorizer()
X_vectorized=vectorizer.fit_transform(X)
#print(X_vectorized)

#splitting data
X_train,X_test,Y_train,Y_test=train_test_split(
    X_vectorized,
    Y,
    test_size=0.2,
    random_state=42
)
#CREATING MODEL
model=MultinomialNB()

#training model
model.fit(X_train,Y_train)

#saving model
with open("spam_model.pkl","wb")as file:
    pickle.dump(model,file)
print("\nModel saved successfully.")

#saving vectorizer
with open("vectorizer.pkl","wb")as file:
    pickle.dump(vectorizer,file)
print("Vectorizer saved successfully.")

#PREDICTION ON DATASET
predictions=model.predict(X_test)

#CHECKING ACCURACY
accuracy=accuracy_score(Y_test,predictions)

''' print("Predictions:",predictions)
print("\nActual Labels:",Y_test)
print("\nAccuracy:",accuracy) '''

#taking user input
user_msg=input("\nEnter Message:")

#convert into list
message_list=[user_msg]

#convert text into numbers
message_vector=vectorizer.transform(message_list)

#prediction
result=model.predict(message_vector)

#probability
probability=model.predict_proba(message_vector)

print("\nCustom Message Prediction:")

if result[0]=="spam":
    print("This Message is Spam.")
else:
    print("This Message is not Spam.")

ham_probabilty=probability[0][0]*100
spam_probability=probability[0][1]*100

print(f"\nHam Probability: {ham_probabilty:.2f}%")
print(f"Spam Probability: {spam_probability:.2f}%")

#confusion matrix
cm=confusion_matrix(Y_test,predictions)
print("\nConfusion Matrix:",cm)