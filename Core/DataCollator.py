import torch
class CustomDataCollator:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer

    def __call__(self,features):
        input_ids=[feature["input_ids"]for feature in features]
        labels=[feature["labels"] for feature in features]

        batch=self.tokenizer.pad(
            {"input_ids":input_ids},
            padding=True,
            return_tensors="pt"
        )
        max_length=batch["input_ids"].shape[1]

        padded_labels=[
            label + [-100] * (max_length - len(label))  for label in labels

        ]
        batch["labels"]=torch.tensor(padded_labels,dtype=torch.long)

        return batch
        
