import random
import gensim.downloader as api

model = api.load("glove-wiki-gigaword-50")

def get_similar_words(word):
    try:
        similar = model.most_similar(word, topn=5)
        return [w for w, score in similar]
    except:
        return []

seed_word = input("enter a word: ").lower()
words = get_similar_words(seed_word)

if not words:
    print("word not found in model vocabulary")
else:
    print("similar words:", words)

    sentence1 = f"{seed_word} is related to {random.choice(words)}."
    sentence2 = f"{random.choice(words)} is important in modern technology."
    sentence3 = f"Many industries use {random.choice(words)} for innovation."
    sentence4 = f"{random.choice(words)} plays a key role in daily life."
    sentence5 = f"The future of {seed_word} depends on {random.choice(words)}."

    paragraph = sentence1 + " " + sentence2 + " " + sentence3 + " " + sentence4 + " " + sentence5

    print("\nGenerated paragraph:\n")
    print(paragraph)
