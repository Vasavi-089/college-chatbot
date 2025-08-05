import json
import random
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Download required NLTK data (only downloads once)
nltk.download('punkt')
nltk.download('wordnet')

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# Load intents JSON
with open('intents.json') as file:
    data = json.load(file)

words = []
classes = []
documents = []

# Preprocess patterns
for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern)
        words.extend(tokens)
        documents.append((tokens, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [lemmatizer.lemmatize(w.lower()) for w in words if w.isalnum()]
words = sorted(set(words))
classes = sorted(set(classes))

# Prepare training data
training_sentences = []
training_labels = []

for doc in documents:
    sentence = ' '.join([lemmatizer.lemmatize(w.lower()) for w in doc[0]])
    training_sentences.append(sentence)
    training_labels.append(classes.index(doc[1]))

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(training_sentences).toarray()
y = np.array(training_labels)

# Train the model
model = LogisticRegression()
model.fit(X, y)

# Predict intent class
def predict_class(sentence):
    sentence = ' '.join([lemmatizer.lemmatize(w.lower()) for w in nltk.word_tokenize(sentence)])
    X_test = vectorizer.transform([sentence]).toarray()
    prediction = model.predict(X_test)[0]
    return classes[prediction]

# Get a response
def get_response(intent_tag):
    for intent in data['intents']:
        if intent['tag'] == intent_tag:
            return random.choice(intent['responses'])

# Chat loop
print("College Bot is ready! Type 'quit' to exit.\n")
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break
    intent = predict_class(user_input)
    response = get_response(intent)
    print("Bot:", response)
