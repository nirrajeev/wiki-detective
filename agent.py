import os
import re
import wikipedia
import google.generativeai as genai
from dotenv import load_dotenv


# 1. Initialize the Model
# Load the variables from the .env file
load_dotenv()

# Fetch the key from the environment
api_key = os.getenv("GEMINI_API_KEY")

# Check if the key was found (good practice to avoid confusing errors)
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

# Initialize the model
genai.configure(api_key=api_key) 
model = genai.GenerativeModel('gemini-3.1-flash-lite-preview')

# 2. Define the Tool
def search_wikipedia(query):
    print(f"\n[Executing Tool: Searching Wikipedia for '{query}']")
    try:
        # Get a concise summary to save context window
        return wikipedia.summary(query, sentences=2)
    except Exception as e:
        return f"Error finding Wikipedia article: {e}"

# 3. The System Prompt (The Brain's Instructions)
system_prompt = """
You are a research assistant. You answer questions by searching Wikipedia.
You run in a loop of Thought, Action, Action Input, Observation.
At the end of the loop, you output an Answer.

Use these exact formats:
Thought: Describe your thoughts about what to do next.
Action: search_wikipedia
Action Input: the search query
Observation: the result of the search tool

If you have the answer, output:
Final Answer: your final response to the user.
"""

# 4. The ReAct Loop
def run_agent(user_question):
    print(f"User: {user_question}\n")
    
    # We maintain the conversation history here
    prompt = f"{system_prompt}\n\nQuestion: {user_question}\n"
    
    # Allow the agent to loop up to 5 times to prevent infinite loops
    for i in range(5):
        # Generate the LLM's response
        response = model.generate_content(prompt).text
        print(response)
        
        # Append the LLM's response to our running prompt history
        prompt += response + "\n"
        
        # Check if the LLM arrived at the final answer
        if "Final Answer:" in response:
            break
            
        # Parse the output to see if the LLM wants to take an Action
        action_match = re.search(r"Action:\s*(.*)", response)
        action_input_match = re.search(r"Action Input:\s*(.*)", response)
        
        if action_match and action_input_match:
            action = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip()
            
            # Execute the python function if the LLM calls it
            if action == "search_wikipedia":
                observation = search_wikipedia(action_input)
                print(f"Observation: {observation}\n")
                
                # Feed the observation back into the prompt for the next loop iteration
                prompt += f"Observation: {observation}\n"
        else:
            # If the LLM breaks format, gently nudge it back
            prompt += "Observation: Error - Could not parse action. Please use the exact Action and Action Input format.\n"

# Run it!
if __name__ == "__main__":
    run_agent("")