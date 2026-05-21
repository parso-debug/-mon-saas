class HFProvider:
    async def generate(self, prompt: str):
        return "HF fallback: " + prompt[:100]
