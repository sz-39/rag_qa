from flask import Flask, request, jsonify, render_template_string

import os

import re

import math

from pathlib import Path

from collections import Counter

import numpy as np

from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_openai import ChatOpenAI



PROJECT_DIR = Path(__file__).parent

DOC_PATH = PROJECT_DIR / "kb.txt"



DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")



CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

N_RETRIEVED = 5





class SimpleTFIDF:

    def __init__(self):

        self.documents = []

        self.doc_terms = []

        self.vocabulary = {}

        self.idf = {}

        self.tfidf_matrix = None

        self._initialized = False



    def tokenize(self, text):

        english_words = re.findall(r'[a-zA-Z]+', text)

        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)

        return english_words + chinese_chars



    def fit(self, texts):

        self.documents = texts

        self.doc_terms = [self.tokenize(t) for t in texts]

        doc_freq = Counter()

        all_terms = Counter()

        for terms in self.doc_terms:

            unique_terms = set(terms)

            doc_freq.update(unique_terms)

            all_terms.update(terms)

        n_docs = len(texts)

        self.vocabulary = {term: idx for idx, term in enumerate(all_terms)}

        vocab_size = len(self.vocabulary)

        self.idf = {}

        for term, idx in self.vocabulary.items():

            self.idf[term] = math.log((n_docs + 1) / (doc_freq[term] + 1)) + 1

        self.tfidf_matrix = np.zeros((n_docs, vocab_size))

        for i, terms in enumerate(self.doc_terms):

            term_counts = Counter(terms)

            for term, count in term_counts.items():

                if term in self.vocabulary:

                    tf = count / len(terms)

                    self.tfidf_matrix[i, self.vocabulary[term]] = tf * self.idf[term]

        norms = np.linalg.norm(self.tfidf_matrix, axis=1, keepdims=True)

        norms = np.where(norms == 0, 1, norms)

        self.tfidf_matrix = self.tfidf_matrix / norms

        self._initialized = True



    def retrieve(self, query, k=3):

        query_terms = self.tokenize(query)

        if not query_terms or not self._initialized:

            return list(range(min(k, len(self.documents)))) if self.documents else [0]

        query_vec = np.zeros(len(self.vocabulary))

        term_counts = Counter(query_terms)

        for term, count in term_counts.items():

            if term in self.vocabulary:

                tf = count / len(query_terms)

                query_vec[self.vocabulary[term]] = tf * self.idf.get(term, 1)

        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)

        scores = self.tfidf_matrix @ query_vec

        top_indices = np.argsort(scores)[::-1][:k]

        return top_indices.tolist()





tfidf_engine = SimpleTFIDF()

content_list = []

rag_chain = None





def init_rag():

    global tfidf_engine, content_list, rag_chain

    if not DOC_PATH.exists():

        print(f"找不到文档: {DOC_PATH}")

        return False

    print("加载知识库...")

    loader = TextLoader(str(DOC_PATH), encoding='utf-8')

    documents = loader.load()

    documents = [doc for doc in documents if doc.page_content.strip()]

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len

    )

    texts = text_splitter.split_documents(documents)

    content_list = [doc.page_content.strip() for doc in texts]

    content_list = [c for c in content_list if len(c) > 20]

    tfidf_engine.fit(content_list)

    print(f"知识库加载完成: {len(content_list)} 个文本块, 词汇表: {len(tfidf_engine.vocabulary)}")



    SYSTEM_PROMPT = """你是一个智能问答助手。请根据下方【参考文档】的内容回答用户的问题。

回答规则：
1. 如果参考文档中有相关信息，请根据文档内容回答，并在回答末尾标注来源章节
2. 如果参考文档中没有相关信息，请基于你的通用知识回答问题，并在回答开头注明（基于通用知识）
3. 回答时使用中文，保持简洁清晰
4. 不要输出根据提供的文档等前缀，直接给出回答内容

【参考文档】
{context}

【用户问题】
{query}

【回答】"""

    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

    llm = ChatOpenAI(

        api_key=DEEPSEEK_API_KEY,

        base_url=DEEPSEEK_BASE_URL,

        model=DEEPSEEK_MODEL,

        temperature=0.7

    )

    rag_chain = prompt | llm | StrOutputParser()

    return True





app = Flask(__name__)


import os
_template_dir = os.path.dirname(os.path.abspath(__file__))
_html_path = os.path.join(_template_dir, 'template.html')
with open(_html_path, 'r', encoding='utf-8') as f:
    HTML_TEMPLATE = f.read()


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/status')
def api_status():
    try:
        if not tfidf_engine._initialized:
            return jsonify({'ready': False, 'error': '知识库未初始化'})
        return jsonify({'ready': True, 'chunks': len(content_list), 'vocab': len(tfidf_engine.vocabulary)})
    except Exception as e:
        return jsonify({'ready': False, 'error': str(e)})


@app.route('/api/ask', methods=['POST'])
def api_ask():
    data = request.get_json()
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'error': '问题不能为空'})
    if not rag_chain or not tfidf_engine._initialized:
        return jsonify({'error': '知识库未初始化'}, 503)
    indices = tfidf_engine.retrieve(question, k=N_RETRIEVED)
    context = [content_list[i] for i in indices if i < len(content_list)]
    try:
        answer = rag_chain.invoke({'context': chr(10)+chr(10).join(context), 'query': question})
        references = []
        for i in indices:
            if i < len(content_list):
                text = content_list[i]
                references.append({
                    'text': text[:200],
                    'full_text': text,
                    'title': '参考来源 ' + str(len(references)+1)
                })
        return jsonify({'answer': answer, 'ref_count': len(context), 'references': references})
    except Exception as e:
        return jsonify({'error': str(e), 'answer': '生成失败: ' + str(e)})


if __name__ == '__main__':
    print('初始化 RAG 系统...')
    if init_rag():
        print('启动网页服务: http://127.0.0.1:5000')
        app.run(host='127.0.0.1', port=5000, debug=False)
    else:
        sys.exit(1)
