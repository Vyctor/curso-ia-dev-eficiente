import nltk

nltk.download('punkt_tab')

def preprocess(text):
  tokens = nltk.word_tokenize(text.lower())
  return [word for word in tokens if word.isalnum()]


documents = [
  "Machine learning is the science of getting computers to act without being explicitly programmed. In the past decade, machine learning has given us self-driving cars, practical speech recognition, effective web search, and a vastly improved understanding of the human genome.",
  "The term 'machine learning' is misused for a variety of things, including weak methods that don't really involve learning (e.g. pattern matching) and methods that really do involve learning (e.g. artificial neural networks) but that are not statistically valid.",
  "The term 'machine learning' is used by computers to learn without being programmed.",
  "Machine learning is a subfield of artificial intelligence, but it is a much broader field. It is a set of methods that allow computers to automatically improve their performance on a task by learning from data, rather than being explicitly programmed to perform the task.",
  "Machine learning is a subfield of artificial intelligence, but it is a much broader field. It is a set of methods that allow computers to automatically improve their performance on a task by learning from data, rather than being explicitly programmed to perform the task.",
]

preprocessed_docs = [" ".join(preprocess(doc)) for doc in documents]

print(preprocessed_docs)
