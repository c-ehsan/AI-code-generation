#import libraries and create global variabels
from .base_Finetune import BaseFineTune
from Core.loader import Loader
from transformers import  Trainer , TrainingArguments , GenerationConfig,DataCollatorForLanguageModeling, EarlyStoppingCallback
from peft import PeftModel , get_peft_model  , LoraConfig
from Core.loader import Loader
from datasets import Dataset
from Core.config import Config
import torch
from Core.DataCollator import CustomDataCollator
#Peft FineTune class
class Peft(BaseFineTune):
    def __init__(self):
        self.data_loader=Loader()
        self.config=Config().load_config()
        initializer=Loader()
        self.model , self.tokenizer=initializer.load_model_and_tokenizer(model_name=self.config["model_name"])
        self.train_data=self.data_loader.load_dataset_func(dataset_part="train")
        self.test_data=self.data_loader.load_dataset_func(dataset_part="test")
        self.device=torch.device("mps" if torch.mps.is_available() else "cpu")

    def tokenizer_func(self,example):
        input_ids_list=[]
        labels_list=[]
        for input , output in zip (example["input"] , example["output"]):
                prompt_messages = [
        {
            "role": "user",
            "content": f"Generate code for the following request:\n{input}"
        }
                                ]
                full_messages=prompt_messages +[{
                    "role":"assistant",
                    "content":output
                }]
                prompt_ids=self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=False
                ).input_ids

                full_ids=self.tokenizer.apply_chat_template(
                    full_messages,
                    tokenize=True,
                    add_generation_prompt=False
                ).input_ids
        
                if full_ids[:len(prompt_ids)]!=prompt_ids:
                    raise ValueError("Prompt tokens are not a prefix of full sequence.")
                
                labels=[-100]*len(prompt_ids) + full_ids[len(prompt_ids):]
                input_ids_list.append(full_ids)
                labels_list.append(labels)
        return {"input_ids":input_ids_list , "labels":labels_list}



        
        


        


    def tokenized_dataset_func(self,data):
        self.tokenized_dataset=data.map(self.tokenizer_func,batched=True)
        self.tokenized_dataset=self.tokenized_dataset.remove_columns(data.column_names)
        return self.tokenized_dataset
    

    def datacollator_func(self):
        self.data_collator=CustomDataCollator(self.tokenizer)

    def build_lora_config(self):
        self.lora_config=LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=False


        )

    def adaptation_lora(self):
        self.peft_model=get_peft_model(self.model,self.lora_config)
        self.peft_model.print_trainable_parameters()
        self.peft_model.enable_input_require_grads()

    


    def training_args_func(self,per_device_train_batch_size:int ,per_device_eval_batch_size:int,epochs:int,learning_rate:int ,logging_steps:int,**kwargs):
        self.training_args=TrainingArguments(
            output_dir="model_config",
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            num_train_epochs=epochs,
            gradient_checkpointing=True,
            learning_rate=learning_rate,
            logging_steps=logging_steps,
            logging_strategy="steps",
            report_to="none",
            max_steps=20,
            **kwargs
        )



    def trainer_func(self):
        self.trainer=Trainer(
            model=self.peft_model,
            args=self.training_args,
            data_collator=self.data_collator,
            train_dataset=self.tokenized_dataset_func(self.train_data),
            eval_dataset=self.tokenized_dataset_func(self.test_data),
            # callbacks=[EarlyStoppingCallback(early_stopping_patience=4)]


        )
        self.trainer.train()

        

    def save_model_func(self):
        self.peft_model.save_pretrained(self.config["Lora_config_path"],from_pt=True)



    def run(self):
        self.datacollator_func()
        self.build_lora_config()
        self.adaptation_lora()
        self.training_args_func(
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            epochs=3,
            learning_rate=0.002,
            logging_steps=50,
            gradient_accumulation_steps=4,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            # load_best_model_at_end=True,
            remove_unused_columns=False,
            save_strategy="epoch",
            warmup_steps=0.01,
            eval_strategy="epoch",
            save_steps=50,
            eval_steps=50
        )
        # self.trainer_func()
        self.save_model_func()
def generate_code(model,tokenizer,prompt):

    messages=[{"role":"user","content":prompt}]
    input_ids=tokenizer.apply_chat_template(
        conversation=messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",

    )
    input_ids = {
    key: value.to(model.device)
    for key, value in input_ids.items()}
    input_length=input_ids["input_ids"].shape[1]
    predictions=[]
    with torch.inference_mode(True):
        output=model.generate(**input_ids,generation_config=GenerationConfig(max_new_tokens=200))
        generated_tokens = output[0][input_length:]
        response=tokenizer.decode(generated_tokens,skip_special_tokens=True)
        predictions.append(response)
    return predictions

if __name__=="__main__":
    config=Config()
    peft=Peft()
    peft.run()
    prompt=prompt = """
Write a Python function named calculator.
It should accept two numbers and an operator (+, -, *, /).
It should return the result.
Handle division by zero.
Return only Python code.
"""
    lora_response=generate_code(peft.peft_model , peft.tokenizer,prompt=prompt)
    base_model_response=generate_code(model=peft.model,tokenizer=peft.tokenizer,prompt=prompt)
    print("Lora Reponse:\n", lora_response,"Base_model_reponse:\n",base_model_response)






    



    
