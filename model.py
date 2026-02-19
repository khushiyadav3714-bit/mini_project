import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from preprocess import clean_text

def main():
    print("Loading dataset...")

    # Load dataset
    data = pd.read_csv("spam.csv", encoding="latin-1")

    # Keep only required columns
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']

    # Convert labels to numbers
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})

    # Clean text
    print("Cleaning text...")
    data['message'] = data['message'].apply(clean_text)

    # TF-IDF Vectorization
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(data['message'])
    y = data['label']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Save model and vectorizer
    pickle.dump(model, open("spam_model.pkl", "wb"))
    pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

    print("\nModel and vectorizer saved successfully!")

if __name__ == "__main__":
    main()
