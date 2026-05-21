class HFProvider:
    async def generate(self, prompt: str):
        return "HF: " + prompt[:100]
