# Boolean search
import os
import nltk
import shutil
from nltk.corpus import stopwords
from nltk.corpus.reader import documents
from whoosh.index import create_in
from whoosh.fields import *
from whoosh.qparser import QueryParser

import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)
nltk.download("punkt_tab")
nltk.download("stopwords")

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
    tokens = [word for word in tokens if word.isalnum()]
    stopwords = set(nltk.corpus.stopwords.words("english")) - {"not", "or", "and"}
    tokens = [word for word in tokens if word not in stopwords]
    return tokens


if os.path.exists("index_dir"):
    shutil.rmtree("index_dir")
os.mkdir("index_dir")


schema = Schema(title=ID(stored=True, unique=True), content=TEXT(stored=True))
index = create_in("index_dir", schema)

writer = index.writer()
for i, doc in enumerate(documents):
    writer.add_document(title=str(i), content=doc)
writer.commit()

query = "machine AND learning"

parser = QueryParser("content", schema=index.schema)
parsed_query = parser.parse(query)


def boolean_search(query, index):
    with index.searcher() as searcher:
        results = searcher.search(query)
        return [(hit["title"], hit["content"]) for hit in results]


print(boolean_search(parsed_query, index))
