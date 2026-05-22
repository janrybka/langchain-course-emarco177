from dotenv import load_dotenv 
import os
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

load_dotenv()

def main():
    print("Hello from langchain-course!")

    information = """
    Some fun things to do in NYC include visiting Central Park, exploring the Metropolitan Museum of Art, and taking a stroll through Times Square.
    Like many big cities, there are also some not-so-fun things to do in NYC, such as getting stuck in traffic or dealing with crowds. However, overall, NYC is a vibrant and exciting city with plenty of fun activities to enjoy.
    Temporarily, the city has been experiencing some challenges, but it continues to be a popular destination for tourists and locals alike. Whether you're interested in culture, food, or entertainment, there's always something fun to do in NYC!
    """

    summary_template = """
    Given the information in the following text {information}, provide a concise and engaging summary:
    1. Short summary (1-2 sentences)
    2. List of fun things to do in NYC
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    comparison_template = """
    You're given two summaries of the same information. Compare them and determine which one is better in terms of clarity, conciseness, and engagement.
    Summary 1: {summary1}
    Summary 2: {summary2}
    Provide a detailed comparison and state which summary is better overall.
    """

    comparison_prompt_template = PromptTemplate(
        input_variables=["summary1", "summary2"],
        template=comparison_template
    )

    llm = ChatGroq(model="qwen/qwen3-32b", temperature=0, max_tokens=None,reasoning_format="parsed",timeout=None,max_retries=2)
    llm1 = ChatOllama(model="gemma4:e2b", temperature=0)
    llmDeep = ChatOllama(model="deepseek-r1:8b", temperature=0)

    chain1 = summary_prompt_template | llm1
    chainDeep = summary_prompt_template | llmDeep
    comparison_chain = comparison_prompt_template | llm

    # if you don't want to do streaming, you can use the invoke method
    response1 = chain1.invoke(input={"information": information})
    response2 = chainDeep.invoke(input={"information": information})
    print(response1.content)
    print(response2.content)

    # Compare the two summaries
    comparison_response = comparison_chain.invoke(input={"summary1": response1.content, "summary2": response2.content})
    print(comparison_response.content)

if __name__ == "__main__":
    main()
