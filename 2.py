import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gensim.downloader import load
import numpy as np

def reduce_dimensions(embeddings):
    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embeddings)
    return reduced_embeddings

def visualize_embeddings(words, reduced_embeddings):
    plt.figure(figsize=(10, 6))
    for i, word in enumerate(words):
        x, y = reduced_embeddings[i]
        plt.scatter(x, y, color='blue', marker='o')
        plt.text(x + 0.02, y + 0.02, word, fontsize=12)
    plt.title("2D visualization of word embedding(PCA)")
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.grid(True)
    plt.show()

def get_similar_word(word, model):
    print(f"\n Top 5 words similar to '{word}:\n")
    similar_words = model.most_similar(word, topn=5)
    for similar_word, similarity in similar_words:
        print(f"{similar_word}(similarity:{similarity:0.4f})")

print("Loading pre-trained Glove model(50 Dimension..)")
model = load("glove-wiki-gigaword-50")

words = ['football', 'basketball', 'soccer', 'tennis', 'cricket',
         'hockey', 'baseball', 'golf', 'volleyball', 'rugby']
embeddings = np.array([model[word] for word in words])
reduced_embeddings = reduce_dimensions(embeddings)
visualize_embeddings(words, reduced_embeddings)
get_similar_word("football", model)
