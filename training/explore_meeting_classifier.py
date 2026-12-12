import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

dataset_path = Path(__file__).resolve().parents[1] / "data" / "meeting_examples.csv"

sentences = []
decision_labels = []
action_item_labels = []

with dataset_path.open(encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        sentences.append(row["text"])
        decision_labels.append(int(row["decision"]))
        action_item_labels.append(int(row["action_item"]))

vectorizer = TfidfVectorizer()
features = vectorizer.fit_transform(sentences)

decision_model = LogisticRegression().fit(features, decision_labels)
action_item_model = LogisticRegression().fit(features, action_item_labels)

example = "We decided to launch next Monday.”"
new_features = vectorizer.transform([example])

print(example)
print("Decision:", decision_model.predict(new_features)[0])
print("Action item:", action_item_model.predict(new_features)[0])
