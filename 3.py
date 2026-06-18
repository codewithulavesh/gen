from gensim.models import Word2Vec
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

stop_words = ["the", "and", "is", "with", "in", "a", "was", "for"]
corpus = [
    "The patient was diagnosed with diabetes",
    "The treatment includes antibiotics",
    "symptoms include fever and fatigue",
    "The doctor prescribed medication",
    "The diagnosis confirmed infection"
]

data = []
for sentence in corpus:
    words = sentence.lower().split()
    words = [w for w in words if w not in stop_words]
    data.append(words)

model = Word2Vec(
    sentences=data,
    vector_size=20,
    window=2,
    min_count=1,
    epochs=10
)

word = input("Enter the word: ").lower()

if word in model.wv:
    print("\n similar words: ")
    for w, score in model.wv.most_similar(word):
        print(w, round(score, 3))
else:
    print("word not found in vocabulary")

words = list(model.wv.index_to_key)
vectors = model.wv[words]

pca = PCA(n_components=2)
result = pca.fit_transform(vectors)
plt.scatter(result[:, 0], result[:, 1])
for i, word in enumerate(words):
    plt.annotate(word, (result[i, 0], result[i, 1]))
plt.title("Word Embedding Visualization")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()
