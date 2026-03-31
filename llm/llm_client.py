"""
LLM client for interacting with the language model
"""

import openai
from typing import List, Dict, Any, Optional
import json
import time
import random


class LLMClient:
    """Client for interacting with the LLM API"""
    
    def __init__(self):
        """
        Initialize the LLM client with API configuration.
        
        Note: Replace placeholder values with your actual API credentials.
        """
        self.base_url = "YOUR_API_BASE_URL"
        self.api_version = "YOUR_API_VERSION"
        self.api_key = "YOUR_API_KEY"
        self.model_name = "gpt-5-2025-08-07"
        self.max_tokens = 1024*16
        
        self.client = openai.AzureOpenAI(
            azure_endpoint=self.base_url,
            api_version=self.api_version,
            api_key=self.api_key,
        )
    
    def create_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Create a chat completion with the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            tools: Optional list of tool definitions for function calling
            max_retries: Number of retry attempts on transient errors (default: 3)
            base_delay: Initial backoff delay in seconds (default: 1.0)
            max_delay: Maximum backoff delay in seconds (default: 5.0)
            
        Returns:
            Dict containing the LLM response
            
        Raises:
            Exception: If all retry attempts fail
        """
        completion_args = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }

        if tools:
            completion_args["tools"] = tools

        last_err: Optional[Exception] = None

        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(**completion_args)
                return json.loads(completion.model_dump_json())
            except Exception as e:
                last_err = e
                if attempt >= max_retries - 1:
                    break
                delay = min(base_delay * (2 ** attempt) + random.random() * 0.3, max_delay)
                time.sleep(delay)

        raise Exception(f"Failed to create chat completion after {max_retries} retries: {last_err}")
