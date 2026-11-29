from flask import Flask, render_template, request, session

from utils.pdf_reader import read_pdf
from utils.text_chunker import chunk_text
from utils.embedder import create_embedding
from utils.vector_store import store_embeddings, search_query
from utils.chatbot import ask_ai

app = Flask(__name__)

# Secret Key
app.secret_key = "secret123"

PDF_PATH = "data/viji.pdf"


# READ PDF 
text = read_pdf(PDF_PATH)
 
# CHUNK TEXT 
chunks = chunk_text(text)
   
# CREATE EMBEDDINGS 
embeddings = []

for chunk in chunks:

    embedding = create_embedding(chunk)

    embeddings.append(embedding)

 
# STORE IN FAISS
 

store_embeddings(chunks, embeddings)

 
# HOME ROUTE 
@app.route("/", methods=["GET", "POST"])

def home():

    answer = ""

    # Create Session Memory
    if "memory" not in session:

        session["memory"] = []

        
    # POST REQUEST 
    if request.method == "POST":

        # User Question
        question = request.form["question"]

        
        # QUESTION EMBEDDING 
        query_embedding = create_embedding(question)
 
        # SEARCH PDF 
        results, distances = search_query(query_embedding)

        # PDF Context
        pdf_context = "\n".join(results)

        
        # LAST 10 CHAT MEMORY 
        memory_context = ""

        for item in session["memory"][-10:]:

            memory_context += f"""
            User: {item['question']}
            AI: {item['answer']}
            """

       
        # FINAL CONTEXT 
        final_context = f"""
        Previous Conversation:
        {memory_context}

        PDF Content:
        {pdf_context}
        """

        
        # ASK AI
        answer = ask_ai(final_context, question)

     
        # SAVE MEMORY
        session["memory"].append({"question": question,"answer": answer })

        session.modified = True

    
    # RETURN HTML
    return render_template("index.html", answer=answer, memory=session["memory"])


# RUN APP


if __name__ == "__main__":

    app.run(debug=True)