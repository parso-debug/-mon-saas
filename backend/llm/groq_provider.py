import os, httpx
class GroqProvider:
    async def generate(self, prompt: str):
        api_key = os.getenv("GROQ_API_KEY", "")
        async with httpx.AsyncClient() as c:
            r = await c.post("https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "llama3-8b-8192", "messages": [{"role": "user", "content": prompt}]},
                timeout=30)
            return r.json()["choices"][0]["message"]["content"]
