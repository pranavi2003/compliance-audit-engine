"""AWS Bedrock provider (Llama 3). Activated with CAE_LLM_PROVIDER=bedrock + AWS creds."""
import json

from compliance_engine.llm.base import LLMProvider


class BedrockProvider(LLMProvider):
    name = "bedrock"

    def __init__(self, model: str = "meta.llama3-70b-instruct-v1:0"):
        import boto3  # lazy import: optional dependency
        self.client = boto3.client("bedrock-runtime")
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        body = {
            "prompt": f"<|begin_of_text|>system\n{system}\nuser\n{prompt}\nassistant\n",
            "max_gen_len": max_tokens,
            "temperature": 0,
        }
        resp = self.client.invoke_model(modelId=self.model, body=json.dumps(body))
        return json.loads(resp["body"].read())["generation"]
