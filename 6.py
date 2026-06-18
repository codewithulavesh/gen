from transformers import pipeline

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    framework="pt"
)

customer_feedback = [
    "I'm happy with the quality, but the delivery was delayed.",
    "The product is good but a bit expensive.",
    "Average experience, nothing special.",
    "It works fine but could be better.",
    "Decent quality, but packaging was poor."
]

print("=== SENTIMENT ANALYSIS RESULTS ===\n")

for feedback in customer_feedback:
    sentiment_result = sentiment_analyzer(feedback)
    sentiment_label = sentiment_result[0]['label']
    sentiment_score = sentiment_result[0]['score']

    print("Feedback:", feedback)
    print("Sentiment:", sentiment_label)
    print("Confidence score:", round(sentiment_score, 2))
    print("-" * 50)
