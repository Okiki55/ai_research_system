from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

class LLM:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", use_api=False, hf_token=None):
        """
        Handles text generation from a local or API-based LLM.
        Args:
            model_name: Name of the model on Hugging Face
            use_api: If True, uses Hugging Face Inference API instead of local model
            hf_token: Your Hugging Face token (required if use_api=True)
        """
        self.model_name = model_name
        self.use_api = use_api
        self.hf_token = hf_token

        if not use_api:
            print(f"🔹 Loading local model: {model_name} (this might take a few minutes)...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
        else:
            from huggingface_hub import InferenceClient
            self.client = InferenceClient(model_name, token=hf_token)
         # core/llm_utils.py

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

class LLM:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", use_api=False, hf_token=None):
        """
        Handles text generation from a local or API-based LLM.
        Args:
            model_name: Name of the model on Hugging Face
            use_api: If True, uses Hugging Face Inference API instead of local model
            hf_token: Your Hugging Face token (required if use_api=True)
        """
        self.model_name = model_name
        self.use_api = use_api
        self.hf_token = hf_token

        if not use_api:
            print(f"🔹 Loading local model: {model_name} (this might take a few minutes)...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
        else:
            from huggingface_hub import InferenceClient
            self.client = InferenceClient(model_name, token=hf_token)
            print(f"✅ Connected to Hugging Face API for {model_name}")

    def generate_text(self, prompt, max_tokens=512, temperature=0.7):
        """
        Generates text from a given prompt.
        """
        if self.use_api:
            response = self.client.text_generation(prompt, max_new_tokens=max_tokens, temperature=temperature)
            return response
        else:
            outputs = self.pipeline(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.1
            )
            return outputs[0]["generated_text"]

   print(f"✅ Connected to Hugging Face API for {model_name}")

    def generate_text(self, prompt, max_tokens=512, temperature=0.7):
        """
        Generates text from a given prompt.
        """
        if self.use_api:
            response = self.client.text_generation(prompt, max_new_tokens=max_tokens, temperature=temperature)
            return response
        else:
            outputs = self.pipeline(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.1
            )
            return outputs[0]["generated_text"]

