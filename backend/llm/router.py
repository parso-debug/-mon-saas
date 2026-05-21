from .groq_provider import GroqProvider
from .huggingface_provider import HFProvider

class LLMRouter:
    def __init__(self):
        self.groq = GroqProvider()
        self.hf = HFProvider()
    async def generate(self, prompt: str):
        try:
            return await self.groq.generate(prompt)
        except Exception:
            return await self.hf.generate(prompt)
