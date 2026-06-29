import argparse
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Pull security tokens and configuration keys out of the hidden environment file
load_dotenv()

# Set up the connection to the OpenAI cloud engine
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Step 1: Create the prompt structure for the editor task
rewrite_prompt = ChatPromptTemplate.from_template(
    "Rewrite this question to be more clear and specific:\n\n{question}"
)
# Link the prompt template, the model, and the text cleaner into the first pipeline
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# Step 2: Create the prompt structure for the expert answering task
answer_prompt = ChatPromptTemplate.from_template(
    "Answer this question clearly and concisely:\n\n{improved_question}"
)
# Link the prompt template, the model, and the text cleaner into the second pipeline
answer_chain = answer_prompt | llm | StrOutputParser()

def full_chain(question: str):
    # Pass the user's raw input through the first chain to get an optimized prompt
    improved_question = rewrite_chain.invoke({"question": question})
    
    # Display the prompt engineering transition results on the terminal interface
    print("\n=== LangChain Demo ===")
    print("Original Question :", question)
    print("Improved Question :", improved_question)
    
    # Set up the console line to print incoming text chunks seamlessly side-by-side
    print("Answer            : ", end="", flush=True)
    
    # --- EXPLANATION FOR THE STREAMING CODE BELOW ---
    # Instead of waiting for the entire paragraph to load over the network,
    # the .stream() method connects a live data feed to the server. 
    # The 'for' loop captures each word fragment the millisecond it is calculated
    # and immediately flushes it to the screen without line breaks or delays.
    for chunk in answer_chain.stream({"improved_question": improved_question}):
        print(chunk, end="", flush=True)
        
    print("\n======================")

def main():
    # Set up command-line arguments so users can pass questions directly from the terminal
    parser = argparse.ArgumentParser(
        description="Rewrite a question and answer it with LangChain + ChatGPT."
    )
    parser.add_argument(
        "question",
        nargs="*",
        default=["what", "is", "ai"],
        help="The original question to rewrite and answer."
    )
    args = parser.parse_args()

    # Reassemble the array of word tokens back into a single cohesive string sentence
    question = " ".join(args.question)
    
    # Pass the final clean string into our processing pipeline function
    full_chain(question)

if __name__ == "__main__":
    main()
