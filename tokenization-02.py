# TF-IDF
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt_tab')

documents = [
  "Machine learning is the science of getting computers to act without being explicitly programmed. In the past decade, machine learning has given us self-driving cars, practical speech recognition, effective web search, and a vastly improved understanding of the human genome.",
  "The term 'machine learning' is misused for a variety of things, including weak methods that don't really involve learning (e.g. pattern matching) and methods that really do involve learning (e.g. artificial neural networks) but that are not statistically valid.",
  "The term 'machine learning' is used by computers to learn without being programmed.",
  "Machine learning is a subfield of artificial intelligence, but it is a much broader field. It is a set of methods that allow computers to automatically improve their performance on a task by learning from data, rather than being explicitly programmed to perform the task.",
  "Machine learning is a subfield of artificial intelligence, but it is a much broader field. It is a set of methods that allow computers to automatically improve their performance on a task by learning from data, rather than being explicitly programmed to perform the task.",
  "Bread is good to health.",
  "A car is a machine.",
  "Im learning computer science.",
]

def preprocess(text):
  text_lower = text.lower()
  tokens = nltk.word_tokenize(text_lower)
  return [word for word in tokens if word.isalnum()]

def search_tfidf(query, vectorizer, tfidf_matrix):
  query_vector = vectorizer.transform([query])
  similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
  sorted_similarities = list(enumerate(similarities))
  return sorted(sorted_similarities, key=lambda x: x[1], reverse=True)

preprocessed_docs = [" ".join(preprocess(doc)) for doc in documents]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(preprocessed_docs)
query = "what is machine learning?"

search_similarities = search_tfidf(query, vectorizer, tfidf_matrix)
print(f"10 top results: {query}")
for doc_index, score in search_similarities[:10]:
  print(f"Score: {score:.4f} - {documents[doc_index]}")