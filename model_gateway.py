"""
IBM watsonx.ai Model Gateway
Handles REST API connection to watsonx.ai with IAM token management
"""

import os
import time
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_KEY = os.getenv("API_KEY")
PROJECT_ID = os.getenv("PROJECT_ID")
CLOUD_URL = os.getenv("CLOUD_URL")
LLM_NAME = os.getenv("LLM_NAME", "ibm/granite-3-8b-instruct")

# Token cache
_token_cache = {
    "token": None,
    "expires_at": 0
}


def _get_iam_token():
    """
    Exchange API key for IBM Cloud IAM Bearer token.
    Tokens are valid for 60 minutes, we cache for 50 minutes.
    """
    current_time = time.time()
    
    # Return cached token if still valid
    if _token_cache["token"] and current_time < _token_cache["expires_at"]:
        return _token_cache["token"]
    
    # Request new token
    token_url = "https://iam.cloud.ibm.com/identity/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        "apikey": API_KEY
    }
    
    response = requests.post(token_url, headers=headers, data=data)
    response.raise_for_status()
    
    token_data = response.json()
    access_token = token_data["access_token"]
    
    # Cache token for 50 minutes (tokens expire after 60)
    _token_cache["token"] = access_token
    _token_cache["expires_at"] = current_time + (50 * 60)
    
    return access_token


def invoke_llm(prompt: str) -> str:
    """
    Send a prompt to IBM watsonx.ai Granite 3 model and return the response.
    
    Args:
        prompt: The text prompt to send to the model
        
    Returns:
        The model's text response
        
    Raises:
        requests.HTTPError: If the API request fails
    """
    token = _get_iam_token()
    
    url = f"{CLOUD_URL}/ml/v1/text/generation?version=2023-05-29"
    
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    
    payload = {
        "input": prompt,
        "parameters": {
            "max_new_tokens": 2048,
            "temperature": 0.0,
            "repetition_penalty": 1.05,
            "stop_sequences": ["```"]
        },
        "model_id": LLM_NAME,
        "project_id": PROJECT_ID
    }
    
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    
    result = response.json()
    generated_text = result["results"][0]["generated_text"]
    
    return generated_text

# Made with Bob
