from gensim.downloader import load

print("Loading pre-trained GloVe model(50D)")
model = load("glove-wiki-gigaword-50")

def ew():
    result = model.most_similar(positive=['father', 'woman'], negative=['man'], topn=1)
    print("\n father - man + woman = ?", result[0][0])
    print("similarity:", result[0][1])

result = model.most_similar(positive=['paris', 'italy'], negative=['france'], topn=1)
print("\nparis - france + italy = ?", result[0][0])
print("similarity:", result[0][1])

result = model.most_similar(positive=['programming'], topn=5)

print("\nTop 5 words most similar to 'programming':")
for word, similarity in result:
    print(word, similarity)

ew()
