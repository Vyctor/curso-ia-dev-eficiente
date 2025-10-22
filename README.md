# Curso de IA - Técnicas de Busca e Recuperação de Informação

Este projeto demonstra diferentes técnicas de busca e recuperação de informação aplicadas a um conjunto de documentos sobre machine learning. O objetivo é comparar a eficácia de diferentes algoritmos de busca textual.

## 📚 Teoria dos Métodos Implementados

### 1. Pré-processamento de Texto (`tokenization-01.py`)

**O que faz:** Implementa as etapas básicas de pré-processamento de texto para preparar os documentos para busca.

**Técnicas utilizadas:**
- **Tokenização**: Divisão do texto em unidades menores (tokens/palavras)
- **Normalização**: Conversão para minúsculas
- **Filtragem**: Remoção de caracteres não alfanuméricos

**Importância:** O pré-processamento é fundamental para melhorar a qualidade da busca, removendo ruído e padronizando o texto.

### 2. Busca por Similaridade - TF-IDF (`tokenization-02.py`)

**Teoria:** TF-IDF (Term Frequency-Inverse Document Frequency) é uma técnica estatística que mede a importância de uma palavra em um documento em relação a uma coleção de documentos.

**Como funciona:**
- **TF (Term Frequency)**: Frequência do termo no documento
- **IDF (Inverse Document Frequency)**: Logaritmo da razão entre o número total de documentos e o número de documentos que contêm o termo
- **TF-IDF = TF × IDF**

**Vantagens:**
- Reduz o peso de palavras muito comuns (stopwords)
- Aumenta o peso de palavras raras e específicas
- Permite busca semântica por similaridade

**Limitações:**
- Não considera a ordem das palavras
- Não captura relações semânticas complexas

### 3. Busca Booleana (`tokenization-03.py`)

**Teoria:** Sistema de busca baseado em operadores lógicos (AND, OR, NOT) que retorna documentos que atendem exatamente aos critérios especificados.

**Características:**
- **Precisão alta**: Retorna apenas documentos que correspondem exatamente à consulta
- **Operadores lógicos**: Suporte a AND, OR, NOT
- **Filtragem de stopwords**: Remove palavras muito comuns
- **Indexação**: Usa o motor de busca Whoosh para eficiência

**Vantagens:**
- Controle preciso sobre os resultados
- Ideal para consultas específicas
- Resultados binários (relevante/não relevante)

**Limitações:**
- Não considera relevância (ranking)
- Pode perder documentos relevantes por não conterem exatamente os termos
- Não lida bem com sinônimos

### 4. Algoritmo BM25 (`tokenization-04.py`)

**Teoria:** BM25 (Best Matching 25) é considerado um dos melhores algoritmos de ranking para busca textual, sendo uma evolução do TF-IDF.

**Como funciona:**
- **Normalização de comprimento**: Considera o tamanho do documento
- **Saturação de frequência**: Limita o impacto de termos muito frequentes
- **Parâmetros ajustáveis**: k1 (controle de saturação) e b (controle de normalização)

**Fórmula BM25:**
```
score(D,Q) = Σ IDF(qi) × (f(qi,D) × (k1 + 1)) / (f(qi,D) + k1 × (1 - b + b × |D|/avgdl))
```

**Vantagens:**
- Melhor que TF-IDF para ranking
- Considera o comprimento do documento
- Parâmetros ajustáveis para diferentes domínios
- Usado por sistemas como Elasticsearch

## 🔍 Comparação dos Métodos

| Método | Precisão | Recall | Complexidade | Uso Ideal |
|--------|----------|--------|--------------|-----------|
| **TF-IDF** | Média | Alta | Baixa | Busca semântica simples |
| **Booleana** | Alta | Baixa | Média | Consultas específicas |
| **BM25** | Alta | Alta | Média | Sistemas de busca modernos |

## 🚀 Como Executar

### Pré-requisitos
```bash
# Instalar dependências
pip install nltk scikit-learn rank-bm25 whoosh
```

### Executar os exemplos
```bash
# Pré-processamento básico
python tokenization-01.py

# Busca TF-IDF
python tokenization-02.py

# Busca booleana
python tokenization-03.py

# Busca BM25
python tokenization-04.py
```

## 📊 Resultados Esperados

### TF-IDF
- Retorna documentos ordenados por similaridade
- Scores entre 0 e 1
- Considera frequência e raridade dos termos

### Busca Booleana
- Retorna documentos que atendem exatamente aos critérios
- Usa operadores lógicos
- Filtra stopwords automaticamente

### BM25
- Ranking mais sofisticado que TF-IDF
- Considera comprimento do documento
- Melhor para sistemas de busca em produção

## 🎯 Aplicações Práticas

- **Sistemas de busca web** (Google, Bing)
- **Motores de busca corporativos**
- **Sistemas de recomendação**
- **Análise de documentos**
- **Chatbots e assistentes virtuais**

## 📈 Próximos Passos

1. **Implementar métricas de avaliação** (Precision, Recall, F1-Score)
2. **Adicionar mais documentos** para testes com datasets maiores
3. **Implementar busca híbrida** combinando diferentes técnicas
4. **Explorar embeddings** (Word2Vec, BERT, GPT)
5. **Criar interface web** com FastAPI

## 🔧 Dependências

- `nltk>=3.9.2` - Processamento de linguagem natural
- `scikit-learn>=1.7.2` - TF-IDF e similaridade de cosseno
- `rank-bm25>=0.2.2` - Implementação do algoritmo BM25
- `whoosh>=2.7.4` - Motor de busca para busca booleana
- `fastapi>=0.119.0` - Framework web para APIs

## 📝 Referências

- [TF-IDF - Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [BM25 - Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
- [NLTK Documentation](https://www.nltk.org/)
- [Whoosh Documentation](https://whoosh.readthedocs.io/)
