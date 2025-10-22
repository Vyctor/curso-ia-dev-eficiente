import nltk
import numpy as np
from rank_bm25 import BM25Okapi

nltk.download("punkt_tab")

documents = [
    "Machine learning is the science of getting computers to act without being explicitly programmed. In the past decade, machine learning has given us self-driving cars, practical speech recognition, effective web search, and a vastly improved understanding of the human genome.",
    "The term 'machine learning' is misused for a variety of things, including weak methods that don't really involve learning (e.g. pattern matching) and methods that really do involve learning (e.g. artificial neural networks) but that are not statistically valid.",
    "The term 'machine learning' is used by computers to learn without being programmed.",
]


def preprocess(text):
    text_lower = text.lower()
    tokens = nltk.word_tokenize(text_lower)
    return [word for word in tokens if word.isalnum()]


def search_bm25(query, bm25):
    tokenized_query = preprocess(query)
    scores = bm25.get_scores(tokenized_query)
    sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return sorted_scores


query = "what is machine learning?"

tokenized_docs = [preprocess(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

scores = search_bm25(query, bm25)

print(f"10 top results: {query}")
for doc_index, score in scores[:10]:
    print(f"Score: {score:.4f} - {documents[doc_index]}")
