import os
import requests


class LLMClient:
    def __init__(self, api_key, model="meta/llama-3.1-70b-instruct"):
        self.api_key = api_key
        self.model = model
        self.url = "https://integrate.api.nvidia.com/v1/chat/completions"

    def generate(self, prompt, temperature=0.0):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": 4000,
        }

        response = requests.post(self.url, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            raise Exception(f"API Error: {response.status_code} - {response.text}")
        data = response.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            raise Exception(f"Unexpected API response format: {data}")
