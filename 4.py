import cohere
import gensim.downloader as api

co = cohere.Client("YOUR_COHERE_API_KEY")

print("Loading word embeddings...")
model = api.load("glove-wiki-gigaword-100")
print("Model loaded successfully")

prompt = "Write a short half-page summary about natural disasters in simple words"

def get_first_enriched_prompt(prompt, topn=3):
    for word in prompt.split():
        try:
            clean_word = word.strip('.,?').lower()
            similar_words = model.most_similar(clean_word, topn=topn)
            for sim, _ in similar_words:
                enriched = prompt.replace(word, sim)
                return enriched
        except:
            continue
    return None

def get_response(text):
    try:
        response = co.chat(
            model="command-a-03-2025",
            message=text + " in around 100-150 words, simple and concise"
        )
        return response.text.strip()
    except Exception as e:
        return f"Error: {e}"

print("\nOriginal Prompt:")
print(prompt)
print("\nResponse:")
print(get_response(prompt))

enriched_prompt = get_first_enriched_prompt(prompt)
if enriched_prompt:
    print("\nEnriched prompt")
    print(enriched_prompt)
    print("\nResponse:")
    print(get_response(enriched_prompt))
else:
    print("\nNo enriched prompt could be generated")
