import os
from dotenv import load_dotenv
import requests
import json
from collections import Counter
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_URL")
MODEL = os.getenv("MODEL")
def call_llm_api(prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 5,
        "logprobs": True, 
        "top_logprobs": 1,    
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    response = requests.post(BASE_URL, json=payload, headers=headers,timeout=(10,360))
    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]

if __name__ == "__main__":
    data = [json.loads(l) for l in open("src/datasets_out/ag_news/raw_stability.jsonl", encoding="utf-8") if l.strip()]

    for i, d in enumerate(data):
        contents = [call_llm_api(d["prompt"]) for _ in range(100)]
        cnt = Counter(contents)
        dom = cnt.most_common(1)[0][0]
        flips = sum(1 for c in contents if c != dom)
        print(f"[{i}] answer={d['answer']!r} k_over_N={d['k_over_N']:.2f} "
            f"unique={len(cnt)} flip_rate={flips/len(contents):.3f} dist={dict(cnt)}")