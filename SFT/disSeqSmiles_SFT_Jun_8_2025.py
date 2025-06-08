import os
import pandas as pd
import torch

datasetPath = '/home/u111169/dtr/Data/'

drug_tar = pd.read_csv(datasetPath + 'rDrugTarget11062023.txt', sep = '\t') # drug target
tar_seq = pd.read_csv(datasetPath + 'targetSeq11222023.csv') # target sequence
drug_smile = pd.read_excel(datasetPath + 'drugSmilesSdf11162023.xlsx') # SMILES structure
tar_dis = pd.read_csv(datasetPath + 'GDA_0_11232023.txt', sep = '\t') # GDA association
mesh_dag = pd.read_excel(datasetPath + 'meshDag11232023.xlsx') # mesh DAG structure
dr_ind = pd.read_csv(datasetPath + 'drugIndication11062023.txt', sep = '\t') # drug indication


# create strings
from new_utils_dis import dataset_gen_dis, texter_dis
df = dataset_gen_dis(drug_tar, tar_seq, drug_smile, tar_dis, mesh_dag, dr_ind)
tex = texter_dis(df)

# tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("diseaseTokenizer")

# dataset prep
from torch.utils.data import Dataset, DataLoader, random_split

dataset = tex
torch.manual_seed(42)

# Split data
dataset_size = len(dataset)
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size

# Use random split to create datasets for training and testing
train_data, val_data = random_split(dataset, [train_size, val_size])

print(f"Train dataset size: {len(train_data)}")
print(f"validation dataset size: {len(val_data)}")

class CustomDataset(Dataset):
    def __init__(self, data, tokenizer, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        input_text = self.data[idx]


        # encode text
        tokenized_inputs = self.tokenizer(input_text, max_length=self.max_length, padding="max_length", truncation=True, return_tensors="pt")

        labels = tokenized_inputs["input_ids"].clone()
        batch = {
            'input_ids': tokenized_inputs['input_ids'],
            'attention_mask': tokenized_inputs['attention_mask'],
            'labels': labels
        }

        return batch


# Create a custom dataset for training
train_dataset = CustomDataset(data=train_data, tokenizer=tokenizer, max_length=768)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)

# Create a custom dataset for validation
val_dataset = CustomDataset(data=val_data, tokenizer=tokenizer, max_length=768)
val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=False)


from trl import SFTTrainer, SFTConfig
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

pretrained_model = '/home/u111169/.cache/huggingface/hub/models--liyuesen--druggpt/snapshots/9c03bc4c40f4c915fdf734396f3f437cc956c4b5'
model = GPT2LMHeadModel.from_pretrained(pretrained_model)
model.resize_token_embeddings(len(tokenizer.get_vocab()))
# Check if GPU is available and if not, use CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Move the model to the GPU
model = model.to(device)


sft_config = SFTConfig(
    output_dir= 'disSftJun2025',
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    save_total_limit=5,
    evaluation_strategy="steps",
    save_strategy = "epoch",
    eval_steps=50,
    logging_dir= 'disSftJun22025',
    logging_strategy="steps",
    logging_steps=25,
    do_eval=True,
    do_train=True,
    learning_rate=5e-5,
    adam_epsilon=1e-08,
    warmup_steps=100,               
    eval_accumulation_steps=2,
    gradient_checkpointing=False,
    auto_find_batch_size=False,
    gradient_accumulation_steps = 2,
    dataloader_drop_last=True,
    save_safetensors=False,  
    max_seq_length = 768

)  


# optimizer
from torch.optim import AdamW as PyTorchAdamW
params = model.parameters()

optimizer = PyTorchAdamW(
    params,
    lr=5e-5,
    eps=1e-08,
)

t_total = (len(train_dataloader) // sft_config.gradient_accumulation_steps) * sft_config.num_train_epochs


# scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=sft_config.warmup_steps,
    num_training_steps=t_total,
)


# trainer
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    optimizers=(optimizer, scheduler),

)

trainer.train()