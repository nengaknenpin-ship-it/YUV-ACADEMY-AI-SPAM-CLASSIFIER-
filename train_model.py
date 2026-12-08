# Creates spam_model.pkl from a small demonstration dataset.
# This is for learning/testing only, not reliable real-world spam detection.

import pickle
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

messages = [
    "Congratulations you won a free iPhone",
    "Claim your free prize now",
    "You have won a lottery",
    "Click here to get free money",
    "Send your bank details to claim prize",
    "Win cash now",
    "You have been selected for a reward",
    "Free airtime waiting for you",
    "Congratulations claim your gift",
    "Get rich quickly with this offer",
    "You won a free ticket",
    "Click this link to win money",
    "Urgent claim your reward",
    "Free shopping voucher available",
    "You are our lucky winner",
    "Call now to claim your prize",
    "Earn money fast from home",
    "Your account has won a bonus",
    "Limited offer claim free gift",
    "Send money to unlock your prize",
    "Hello how are you doing",
    "Good morning my friend",
    "Are you coming to school today",
    "Please call me when you arrive",
    "I will see you tomorrow",
    "How was your examination",
    "Thank you for your help",
    "Please send me the assignment",
    "We have a meeting tomorrow",
    "I am going to the market",
    "Happy birthday to you",
    "What time is the football match",
    "I am on my way home",
    "Please remember to buy bread",
    "See you at school tomorrow",
    "Have a wonderful day",
    "Can you help me with my homework",
    "I will call you later",
    "The teacher gave us an assignment",
    "Good night and sleep well",
]
labels = ["spam"] * 20 + ["ham"] * 20

df = pd.DataFrame({"message": messages, "label": labels})

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(df["message"], df["label"])

model_path = Path(__file__).with_name("spam_model.pkl")
with model_path.open("wb") as file:
    pickle.dump(model, file)

print(f"Model saved to {model_path}")
