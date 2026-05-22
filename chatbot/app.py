from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os
import re

app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

embeddings = download_hugging_face_embeddings()

index_name = "medicalbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.3}
)

llm = ChatGroq(
    temperature=0.4,
    model="llama-3.1-8b-instant",
    max_tokens=500
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ── Greetings (your original — unchanged) ─────────────────────────────────────
GREETINGS = {"hi", "hello", "hey", "hii", "helo", "howdy", "greetings",
             "good morning", "good evening", "good afternoon", "sup", "what's up"}

GREETING_RESPONSE = "Hello! 👋 I'm your Medical Assistant. How can I help you today? Feel free to ask me about any symptoms, conditions, or treatments."

# ── Non-medical blocklist (names / places / random words only) ─────────────────
NON_MEDICAL_WORDS = {
    # politicians / public figures
    "modi", "gandhi", "trump", "biden", "obama", "putin", "musk", "bezos",
    "gates", "zuckerberg", "elon", "rahul", "kejriwal", "boris", "macron",
    "trudeau", "zelenskyy", "narendra", "manmohan", "indira",
    # common first names
    "harini", "eksha", "riya", "priya", "pooja", "neha", "ananya", "kavya",
    "divya", "sneha", "anjali", "meera", "tanya", "ishita", "rohan",
    "arjun", "vikram", "suresh", "ramesh", "mahesh", "aisha", "zara",
    # tech / companies
    "google", "apple", "microsoft", "amazon", "netflix", "twitter",
    "facebook", "instagram", "youtube", "whatsapp", "chatgpt", "openai",
    # countries / cities (standalone, not in a medical context)
    "india", "pakistan", "china", "america", "england", "australia",
    "japan", "france", "germany", "russia", "delhi", "mumbai", "bangalore",
    # sports / entertainment / finance
    "cricket", "football", "movie", "song", "music", "pizza",
    "politics", "crypto", "bitcoin", "stock", "weather", "news",
}

NON_MEDICAL_RESPONSE = (
    "⚠️ I can only answer medical questions.\n\n"
    "Please ask about a disease, symptom, treatment, or health condition.\n"
    "Examples: *diabetes*, *cold*, *headache*, *asthma*, *fever*"
)


def is_non_medical(msg: str) -> bool:
    """
    Returns True only when ALL words in the message are in the non-medical blocklist.
    Single real medical words like 'cold', 'asthma', 'fever' are NOT in the list
    so they always pass through to the LLM.
    """
    words = re.findall(r'\b[a-z]+\b', msg.lower())
    if not words:
        return False
    return all(w in NON_MEDICAL_WORDS for w in words)


@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"].strip()
    print(f"User query: {msg}")

    # 1. Greeting check (your original — unchanged)
    if msg.lower() in GREETINGS:
        return GREETING_RESPONSE

    # 2. Block only clearly non-medical inputs (names, places, etc.)
    if is_non_medical(msg):
        print(f"Blocked: {msg}")
        return NON_MEDICAL_RESPONSE

    # 3. Expand query (your original — unchanged)
    input_query = f"Medical information about: {msg}. Causes, symptoms, and treatment."

    # 4. Run RAG chain (your original — unchanged)
    response = rag_chain.invoke({"input": input_query})
    answer = response["answer"]
    print(f"Response: {answer}")
    return str(answer)


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)