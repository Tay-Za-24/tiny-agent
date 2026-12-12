
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sentences = [
    "I will send the report",
    "I will finish the design",
    "I will update the document",
    "We approved the design",
    "We agreed on the budget",
    "How was your weekend",
]

labels = [1, 1, 1, 0, 0, 0]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(sentences)

# Train the classifier
model = LogisticRegression()
model.fit(X, labels)

# Give it a previously unseen sentence
new_sentence = ["I will send the invoice"]
new_X = vectorizer.transform(new_sentence)

print("Prediction:", model.predict(new_X))
print("Probabilities:", model.predict_proba(new_X))

print("\nLearned model weights:")

for word, weight in zip(
    vectorizer.get_feature_names_out(),
    model.coef_[0]
):
    print(f"{word:12} {weight:+.6f}")

print("\nBias:", model.intercept_)
