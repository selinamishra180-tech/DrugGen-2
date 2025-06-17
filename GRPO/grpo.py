#  Imports 
import os
import csv
from csv import QUOTE_MINIMAL
import torch
import pandas as pd
from plapt import Plapt
from plapt_example_with_validation import check_smiles
from ppo_utils_dis import dataset_gen_dis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer ,AutoModelForCausalLM, AutoModel
from datasets import Dataset
import torch.nn.functional as F
from transformers import AutoConfig
from trl import GRPOConfig, GRPOTrainer
import time
from datasets import Dataset 

############################################
# PARAMS 
############################################
PATH2MODEL = "" 
PATH2TOKENIZER = "/home/u111169/dtr/disSeqSmilesSFT/diseaseTokenizer"
OUTPUT_DIR = "" 
TRAIL_OUT_PATH = ""
logging_dir = "" 
max_seq_length = 1024
max_prompt_length = 768
max_completion_length = max_seq_length - max_prompt_length
#########
per_device_train_batch_size = 4
num_generations = 4
#########
num_train_epochs = 1
warmup_steps = 10
learning_rate = 1e-6
save_steps = 1
save_total_limit = 3
logging_steps = 1
device = 'cuda' if torch.cuda.is_available() else 'cpu'
df_ApprovedSmiles = pd.read_csv('/home/u111169/dtr/Data/drugSmilesSdf11162023.csv')


############################################
#  Load Model and Tokenizer 
############################################
model = AutoModelForCausalLM.from_pretrained(PATH2MODEL)
tokenizer = AutoTokenizer.from_pretrained(PATH2TOKENIZER)

############################################
# build dataset
############################################
def tensor_size(prompt):
    input_ids = tokenizer(prompt, return_tensors='pt')["input_ids"]
    return input_ids.size(1)

datasetPath = '/home/u111169/dtr/Data/'
drug_tar = pd.read_csv(datasetPath + 'rDrugTarget11062023.txt', sep = '\t') # drug target
tar_seq = pd.read_csv(datasetPath + 'targetSeq11222023.csv') # target sequence
drug_smile = pd.read_excel(datasetPath + 'drugSmilesSdf11162023.xlsx') # SMILES structure
tar_dis = pd.read_csv(datasetPath + 'GDA_0_11232023.txt', sep = '\t') # GDA association
mesh_dag = pd.read_excel(datasetPath + 'meshDag11232023.xlsx') # mesh DAG structure
dr_ind = pd.read_csv(datasetPath + 'drugIndication11062023.txt', sep = '\t') # drug indication

# create strings
df = dataset_gen_dis(drug_tar, tar_seq, drug_smile, tar_dis, mesh_dag, dr_ind)
unique_mesh_seq = df[['mesh', 'sequence']].drop_duplicates()
ind_unique = unique_mesh_seq.index
df = df.iloc[ind_unique]

df["prompt"] = "<|startoftext|>" + "<D>" + df['mesh'] + '<P>' + df['sequence'] + '<L>'
df['tensor_size'] = df['prompt'].apply(tensor_size)
df = df[df['tensor_size'] <= 768]

df.dropna(inplace= True)

dataset = Dataset.from_pandas(df)
############################################
# reward functions 
############################################

## 1. plapt 
plapt = Plapt()

def plapt_reward(prompts, completions, **kwargs) -> list:
    rewards = []

    for prompt, smi in zip(prompts, completions):
        penalty = check_smiles(smi)
        if not penalty:
            match = re.search(r'(?<=<P>).*?(?=<L>)', prompt)
            seq = match.group()
            result = plapt.predict_affinity([seq], [smi])
            reward = result[0]["neg_log10_affinity_M"]
        else:
            reward = 0
        rewards.append(reward)
 
    ###### PRINT AND SAVE ######
    outputs = []
    for i in range(len(prompts)): 
        output = f"""{'-'*20}\n\\n\n\nInputs:\n{prompts[i]}\n\n\nResponse:\n{completions[i]}\n\nScore:\n{rewards[i]}"""
        outputs.append(output)

    combined_out = "combined_out:\n\n" + "\n\n".join(outputs)
    try:
        with open(f"{TRAIL_OUT_PATH}", "a") as f:
            f.write(combined_out)
    except Exception as e:
        print(f"Failed to write to log file: {e}")
    print(combined_out)

    return rewards

## 2.repeated batch 
def repeated_in_batch_reward(prompts, completions, **kwargs) -> list: 
    rewards = []
    for com in completions : 
        penalty = check_smiles(com)
        if not penalty:
            if completions.count(com) > 1:
                rewards.append(0)
            else: 
                rewards.append(1)
        else: 
            rewards.append(0)
            
    return rewards

## 3. similar to approved 
def repeated_in_approved_list_reward(prompts, completions, **kwargs) -> list: 
    rewards = []
    for com in completions : 
        penalty = check_smiles(com)
        if not penalty:
            if com in df_ApprovedSmiles["smiles"].values : 
                rewards.append(0)
            else: 
                rewards.append(1)
        else: 
            rewards.append(0)
    return rewards


############################################
# trainer 
############################################

grpo_config = {
    # Standard Training Arguments
    "output_dir": OUTPUT_DIR,
    "overwrite_output_dir": False,
    "do_train": True,
    "do_eval": False,
    "do_predict": False,
    "per_device_train_batch_size": per_device_train_batch_size,
    "gradient_accumulation_steps": 1,
    "learning_rate": learning_rate,
    "lr_scheduler_type": "cosine",
    "weight_decay": 0.1,
    "optim": "adamw_torch",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "max_grad_norm": 1.0,
    "num_train_epochs": num_train_epochs,
    "max_steps": -1,
    "warmup_steps": warmup_steps,
    "logging_dir": logging_dir,
    "logging_strategy": "steps",
    "logging_first_step": False,
    "logging_steps": logging_steps,
    "logging_nan_inf_filter": True,
    "save_strategy": "steps",
    "save_steps": save_steps,
    "save_total_limit": save_total_limit,
    "save_safetensors": True,
    "no_cuda": False,
    "seed": 42,
    "data_seed": 42,
    "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    "report_to": "none",

    # Generation Parameters
    "max_prompt_length": max_prompt_length,     
    "num_generations": num_generations,         
    "max_completion_length": max_completion_length,  
    "temperature": 1.0,            

}
training_args = GRPOConfig(**grpo_config)

trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        plapt_reward ,
        repeated_in_batch_reward, 
        repeated_in_approved_list_reward
    ],
    args = training_args,
    train_dataset = dataset,
)

trainer.train()