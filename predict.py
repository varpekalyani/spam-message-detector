import pickle

# loading saved model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

# loading saved vectorizer
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# user input
user_message = input("Enter a message: ")

# converting into list
message_list = [user_message]

# text preprocessing
message_vector = vectorizer.transform(message_list)

# prediction
result = model.predict(message_vector)

# probability
probability = model.predict_proba(message_vector)

# extracting probabilities
ham_probability = probability[0][0] * 100
spam_probability = probability[0][1] * 100

print("\nPrediction:")

if result[0] == "spam":
    print("This message is SPAM")
else:
    print("This message is HAM")

print(f"\nHam Probability: {ham_probability:.2f}%")
print(f"Spam Probability: {spam_probability:.2f}%")