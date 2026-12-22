# Spam Detection using NLP
# We read the messages from data/spam.csv, clean them up,
# and then try 2 algorithms to find spam:
#   1. Rule based (spam keywords)
#   2. Naive Bayes

import re

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


# download nltk stuff (only happens the first time)
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

LABEL_NAMES = {0: "HAM", 1: "SPAM"}

# some messages that are not in the dataset, to test the models at the end
NEW_MESSAGES = [
    "Congratulations! You have WON a free iPhone. Call 09061701461 to claim now",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT! Your account has a cash prize waiting. Reply YES to claim",
    "Can you send me the NLP notes from today's class?",
]


def loadDataset(path="data/spam.csv"):
    data = pd.read_csv(path, encoding="utf-8")

    # remove empty rows and repeated messages
    data = data.dropna()
    data = data.drop_duplicates()

    # ham = 0, spam = 1
    data["label"] = data["Category"].map({"ham": 0, "spam": 1})
    return data


def preprocessText(text):
    text = text.lower()

    # links become "url" and numbers become "number"
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\d+", " number ", text)

    # remove everything that is not a letter
    text = re.sub(r"[^a-z\s]", " ", text)

    words = word_tokenize(text)

    cleanWords = []
    for word in words:
        if word in STOP_WORDS:
            continue
        if len(word) < 2:
            continue

        word = lemmatizer.lemmatize(word)  # prizes -> prize
        word = stemmer.stem(word)          # winning -> win
        cleanWords.append(word)

    return " ".join(cleanWords)


def printResults(name, testLabels, testPredictions, newPredictions):
    accuracy = accuracy_score(testLabels, testPredictions)
    accuracy = round(accuracy * 100, 2)

    print()
    print("==========", name, "==========")
    print("Accuracy:", accuracy, "%")
    print(classification_report(testLabels, testPredictions, target_names=["Ham", "Spam"], digits=3))

    print("Predictions on new messages:")
    for i in range(len(NEW_MESSAGES)):
        result = LABEL_NAMES[newPredictions[i]]
        print("  " + result + " -> " + NEW_MESSAGES[i])


# ------------------------------------------------------------
# Algorithm 1: Rule based
# every spam word gives some points, if the total is 4 or more it's spam
# ------------------------------------------------------------

SPAM_KEYWORDS = {
    "free": 2,
    "win": 2,
    "winner": 3,
    "prize": 3,
    "cash": 2,
    "claim": 3,
    "urgent": 2,
    "txt": 2,
    "text": 1,
    "call": 1,
    "mobile": 1,
    "offer": 1,
    "award": 3,
    "guaranteed": 3,
    "reply": 1,
    "stop": 1,
    "number": 1,
    "url": 2,
}
RULE_THRESHOLD = 4

# the messages get stemmed in preprocessText, so we stem the keywords too
# otherwise "winner" would never match
STEMMED_KEYWORDS = {}
for keyword in SPAM_KEYWORDS:
    stemmedWord = stemmer.stem(keyword)
    STEMMED_KEYWORDS[stemmedWord] = SPAM_KEYWORDS[keyword]


def ruleBasedScore(cleanText):
    score = 0
    words = cleanText.split()

    for word in words:
        if word in STEMMED_KEYWORDS:
            score = score + STEMMED_KEYWORDS[word]

    return score


def ruleBasedPredict(cleanTexts):
    predictions = []

    for text in cleanTexts:
        score = ruleBasedScore(text)
        if score >= RULE_THRESHOLD:
            predictions.append(1)
        else:
            predictions.append(0)

    return predictions


def runRuleBased(testTexts, testLabels, newCleanTexts):
    # no training here, we just check the keywords
    testPredictions = ruleBasedPredict(testTexts)
    newPredictions = ruleBasedPredict(newCleanTexts)

    printResults("Rule-Based", testLabels, testPredictions, newPredictions)


# ------------------------------------------------------------
# Algorithm 2: Naive Bayes
# counts how many times each word shows up in spam and in ham,
# and uses that to guess the probability of a new message being spam
# ------------------------------------------------------------

def runNaiveBayes(trainTexts, trainLabels, testTexts, testLabels, newCleanTexts):
    # turn the text into word counts
    vectorizer = CountVectorizer()
    trainCounts = vectorizer.fit_transform(trainTexts)
    testCounts = vectorizer.transform(testTexts)
    newCounts = vectorizer.transform(newCleanTexts)

    # train the model
    model = MultinomialNB()
    model.fit(trainCounts, trainLabels)

    testPredictions = model.predict(testCounts)
    newPredictions = model.predict(newCounts)

    printResults("Naive Bayes", testLabels, testPredictions, newPredictions)


def main():
    data = loadDataset()
    print("Total messages:", len(data))
    print(data["Category"].value_counts())

    # clean every message
    data["clean_text"] = data["Message"].apply(preprocessText)

    print()
    print("Preprocessing example:")
    print("  Before:", data["Message"].iloc[2])
    print("  After :", data["clean_text"].iloc[2])

    # 80% for training, 20% for testing
    # stratify keeps the same amount of spam in both parts
    trainTexts, testTexts, trainLabels, testLabels = train_test_split(
        data["clean_text"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    # clean the new test messages too
    newCleanTexts = []
    for message in NEW_MESSAGES:
        newCleanTexts.append(preprocessText(message))

    runRuleBased(testTexts, testLabels, newCleanTexts)
    runNaiveBayes(trainTexts, trainLabels, testTexts, testLabels, newCleanTexts)


main()
