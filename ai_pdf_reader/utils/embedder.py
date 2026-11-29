from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=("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"),
    base_url="https://openrouter.ai/api/v1"
)

def create_embedding(text):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding

