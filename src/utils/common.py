#!/usr/bin/env python3

import openai


def chat(prompt: str, model: str, api_key: str, model_base_url: str) -> str:
    client = openai.OpenAI(api_key=api_key, base_url=model_base_url)
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        extra_body={"enable_thinking": False},
        stream=False,
    )

