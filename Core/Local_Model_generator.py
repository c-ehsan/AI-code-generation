from Core.base_generator import Generator
from Core.Elapsed_time_func import ElapsedTimerFunction
from Core.loader import Loader
from Core.config import Config
from transformers import GenerationConfig
import torch
elapsed_timer_func=ElapsedTimerFunction()
class LocalModelGenerator(Generator):
    def __init__(self):
        self.config=Config()
        initializer=Loader()
        self.model , self.tokenizer=initializer.load_model_and_tokenizer(self.config["model_name"])

        
    @elapsed_timer_func
    def generate_code(self, prompt)->str:
        messages=[{"role":"user","content":prompt}]
        input_ids=self.tokenizer.apply_chat_template(
            conversation=messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",

        )
        input_ids = {
        key: value.to(self.model.device)
        for key, value in input_ids.items()}
        input_length=input_ids["input_ids"].shape[1]
        predictions=[]
        with torch.inference_mode(True):
            output=self.model.generate(**input_ids,generation_config=GenerationConfig(max_new_tokens=200))
            generated_tokens = output[0][input_length:]
            response=self.tokenizer.decode(generated_tokens,skip_special_tokens=True) , messages=[{"role":"user","content":prompt}]
        input_ids=self.tokenizer.apply_chat_template(
            conversation=messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",

        )
        input_ids = {
        key: value.to(self.model.device)
        for key, value in input_ids.items()}
        input_length=input_ids["input_ids"].shape[1]
        with torch.inference_mode(True):
            output=self.model.generate(**input_ids,generation_config=GenerationConfig(max_new_tokens=200))
            generated_tokens = output[0][input_length:]
            response=self.tokenizer.decode(generated_tokens,skip_special_tokens=True)
            return response


if __name__=="__main__":
    localmodel=LocalModelGenerator()
    localmodel.generate_code()