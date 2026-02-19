import pickle
from preprocess import clean_text

# Load saved model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

print("📩 Spam Email Detection App")
print("Type 'exit' to quit\n")

while True:
    message = input("Enter a message: ")

    if message.lower() == "exit":
        print("Exiting application...")
        break

    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        print("🚨 Spam Message\n")
    else:
        print("✅ Not Spam\n")
