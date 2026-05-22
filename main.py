from dotenv import load_dotenv 
import os
from langchain_groq import ChatGroq

load_dotenv()

def main():
    print("Hello from langchain-course!")

    llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
        # other params...
    )

    # stream the response back from the model
    for m in llm.stream("Tell me fun things to do in NYC"):
        print(m.content, end="", flush=True)

    # if you don't want to do streaming, you can use the invoke method
    # llm.invoke("Tell me fun things to do in NYC")

if __name__ == "__main__":
    main()
