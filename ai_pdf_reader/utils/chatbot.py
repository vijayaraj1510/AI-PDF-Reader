from openai import OpenAI
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

# OpenRouter Client
client = OpenAI(

    api_key=os.getenv("OPENROUTER_API_KEY"),

    base_url="https://openrouter.ai/api/v1"

)

# =========================
# ASK AI FUNCTION
# =========================

def ask_ai(context, question):

    prompt = f"""
You are a helpful AI assistant.

You remember previous conversations.

Use the conversation memory and PDF content properly.

Context:
{context}

User Question:
{question}

Answer naturally.
"""

    response = client.chat.completions.create(

        model="openai/gpt-3.5-turbo",

        messages=[

            {
                "role": "system",
                "content": "You are a memory chatbot."
            },

            {
                "role": "user",
                "content": prompt
            }

        ]

    )

    return response.choices[0].message.content