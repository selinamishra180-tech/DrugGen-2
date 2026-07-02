import argparse
import json
import logging
import os
from typing import Iterable

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GPT2LMHeadModel


MODEL_NAME = "alimotahharynia/DrugGen-2"
DATASET_NAME = "alimotahharynia/approved_disease_target_drug"
UNIPROT_KEY = "uniprot_sequence"
DISEASE_KEY = "disease_map"


def setup_logging(output_file: str) -> None:
    log_filename = os.path.splitext(output_file)[0] + ".log"
    logging.getLogger().handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


def get_device() -> str:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    logging.info(f"Loading model and tokenizer: {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = GPT2LMHeadModel.from_pretrained(model_name)
        device = get_device()
        logging.info(f"Moving model to {device.upper()} device.")
        model = model.to(device)
        model.eval()
        return model, tokenizer
    except Exception as e:
        logging.error(f"Error loading model and tokenizer: {e}")
        raise RuntimeError(f"Failed to load model and tokenizer: {e}") from e


def load_reference_data(
    dataset_name: str = DATASET_NAME,
    uniprot_key: str = UNIPROT_KEY,
    disease_key: str = DISEASE_KEY,
):
    try:
        uniprot_dataset = load_dataset(dataset_name, uniprot_key)
        uniprot_to_sequence = {
            row["uniprot_id"]: normalize_sequence(row["sequence"])
            for row in uniprot_dataset[uniprot_key]
        }

        disease_dataset = load_dataset(dataset_name, disease_key)
        disease_map = {}
        for row in disease_dataset[disease_key]:
            dag_codes = [
                row.get(f"dagN{i}")
                for i in range(12)
                if row.get(f"dagN{i}") is not None
            ]
            disease_map[row["meshHeading"]] = {
                "mesh_uid": row["meshUid"],
                "mesh_heading": row.get("meshHeading", ""),
                "mesh_dag": dag_codes,
            }

        logging.info("Disease and UniProt datasets loaded successfully.")
        return uniprot_to_sequence, disease_map
    except Exception as e:
        logging.error(f"Error loading datasets: {e}")
        raise RuntimeError(f"Failed to load datasets: {e}") from e


def normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence).split()).upper()


def parse_csv_values(value) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        values = value
    else:
        values = str(value).split(",")
    cleaned = [item.strip() for item in values if str(item).strip()]
    return cleaned or None


class SMILESGenerator:
    def __init__(
        self,
        model=None,
        tokenizer=None,
        uniprot_to_sequence=None,
        disease_map=None,
        max_retries: int = 30,
    ):
        if model is None or tokenizer is None:
            model, tokenizer = load_model_and_tokenizer()
        if uniprot_to_sequence is None or disease_map is None:
            uniprot_to_sequence, disease_map = load_reference_data()

        self.model = model
        self.tokenizer = tokenizer
        self.uniprot_to_sequence = uniprot_to_sequence
        self.disease_map = disease_map
        self.max_retries = max_retries
        self.device = get_device()
        self.model.to(self.device)
        self.model.eval()

        self.generation_kwargs = {
            "do_sample": True,
            "max_length": 1024,
            "num_return_sequences": 25,
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

    def generate_smiles(self, mesh_dag_str: str, sequence: str, num_generated: int) -> list[str]:
        if not mesh_dag_str or not sequence:
            raise ValueError("Both disease and target information must be provided!")

        sequence = normalize_sequence(sequence)
        prompt = f"<|startoftext|><D>{mesh_dag_str}<P>{sequence}<L>"
        logging.info(f"Generating SMILES with prompt: {prompt[:60]}...")

        encoded_prompt = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.device)
        generated_smiles_set = set()
        retries = 0

        while len(generated_smiles_set) < num_generated:
            if retries >= self.max_retries:
                logging.warning("Max retries reached. Returning what has been generated so far.")
                break

            with torch.no_grad():
                sample_outputs = self.model.generate(encoded_prompt, **self.generation_kwargs)

            for sample_output in sample_outputs:
                output_decode = self.tokenizer.decode(sample_output, skip_special_tokens=False)
                try:
                    gen = output_decode.split("<L>")[1].split("<|endoftext|>")[0]
                    gen = gen.strip()
                    if gen:
                        generated_smiles_set.add(gen)
                except (IndexError, AttributeError) as e:
                    logging.warning(f"Failed to parse small molecule due to error: {str(e)}. Skipping.")

            retries += 1

        return list(generated_smiles_set)[:num_generated]

    def generate_smiles_data(
        self,
        list_of_disease_names=None,
        list_of_mesh_ids=None,
        list_of_mesh_dag=None,
        list_of_sequences=None,
        list_of_uniprot_ids=None,
        num_generated: int = 25,
    ) -> pd.DataFrame:
        disease_rows, invalid_disease_names, invalid_mesh_ids = self.resolve_disease_data(
            disease_names=list_of_disease_names,
            mesh_ids=list_of_mesh_ids,
            mesh_dags=list_of_mesh_dag,
        )
        sequence_inputs, invalid_uniprot_ids = self.resolve_sequence_data(
            sequences=list_of_sequences,
            uniprot_ids=list_of_uniprot_ids,
        )

        data = []

        if disease_rows and sequence_inputs:
            for disease_row in disease_rows:
                for sequence in sequence_inputs:
                    if not disease_row["mesh_dag_str"]:
                        data.append(self.status_row(
                            disease_row["disease_name"],
                            disease_row["mesh_id"],
                            "N/A",
                            self.sequence_to_uniprot(sequence),
                            sequence,
                            ["N/A"],
                            "No MeSH DAG available for this disease; generation skipped.",
                        ))
                        continue

                    smiles = self.generate_smiles(disease_row["mesh_dag_str"], sequence, num_generated)
                    data.append(self.status_row(
                        disease_row["disease_name"],
                        disease_row["mesh_id"],
                        disease_row["mesh_dag_str"],
                        self.sequence_to_uniprot(sequence),
                        sequence,
                        smiles,
                        "Generated",
                    ))
        elif disease_rows:
            for disease_row in disease_rows:
                data.append(self.status_row(
                    disease_row["disease_name"],
                    disease_row["mesh_id"],
                    disease_row["mesh_dag_str"] or "N/A",
                    "N/A",
                    "N/A",
                    ["N/A"],
                    "Missing protein sequence or valid UniProt ID; generation requires both disease DAG and protein sequence.",
                ))
        elif sequence_inputs:
            for sequence in sequence_inputs:
                data.append(self.status_row(
                    "N/A",
                    "N/A",
                    "N/A",
                    self.sequence_to_uniprot(sequence),
                    sequence,
                    ["N/A"],
                    "Missing disease name, MeSH ID, or MeSH DAG; generation requires both disease DAG and protein sequence.",
                ))
        else:
            data.append(self.status_row(
                "N/A",
                "N/A",
                "N/A",
                "N/A",
                "N/A",
                ["N/A"],
                "Provide at least one disease identifier and one protein identifier or sequence.",
            ))

        for invalid_uid in invalid_uniprot_ids:
            data.append(self.status_row("N/A", "N/A", "N/A", invalid_uid, "N/A", ["N/A"], "Invalid UniProt ID."))

        for invalid_disease in invalid_disease_names:
            data.append(self.status_row(invalid_disease, "N/A", "N/A", "N/A", "N/A", ["N/A"], "Invalid disease name."))

        for invalid_mesh_id in invalid_mesh_ids:
            data.append(self.status_row("N/A", invalid_mesh_id, "N/A", "N/A", "N/A", ["N/A"], "Invalid MeSH ID."))

        return pd.DataFrame(data)

    def resolve_disease_data(self, disease_names=None, mesh_ids=None, mesh_dags=None):
        disease_rows = []
        invalid_disease_names = []
        invalid_mesh_ids = []

        for disease_name in disease_names or []:
            if not disease_name.strip():
                continue
            if disease_name in self.disease_map:
                info = self.disease_map[disease_name]
                self.append_disease_rows(disease_rows, disease_name, info["mesh_uid"], info["mesh_dag"])
            else:
                invalid_disease_names.append(disease_name)

        for mesh_id in mesh_ids or []:
            found = False
            for disease_name, info in self.disease_map.items():
                if info["mesh_uid"] == mesh_id:
                    self.append_disease_rows(disease_rows, disease_name, mesh_id, info["mesh_dag"])
                    found = True
                    break
            if not found:
                invalid_mesh_ids.append(mesh_id)

        for mesh_dag in mesh_dags or []:
            found_match = False
            for disease_name, info in self.disease_map.items():
                if mesh_dag in info["mesh_dag"]:
                    disease_rows.append({
                        "disease_name": disease_name,
                        "mesh_id": info["mesh_uid"],
                        "mesh_dag_str": mesh_dag,
                    })
                    found_match = True
                    break
            if not found_match:
                disease_rows.append({
                    "disease_name": "N/A",
                    "mesh_id": "N/A",
                    "mesh_dag_str": mesh_dag,
                })

        return self.dedupe_disease_rows(disease_rows), invalid_disease_names, invalid_mesh_ids

    @staticmethod
    def append_disease_rows(rows: list[dict], disease_name: str, mesh_id: str, dag_codes: Iterable[str]) -> None:
        if dag_codes:
            for code in dag_codes:
                rows.append({
                    "disease_name": disease_name,
                    "mesh_id": mesh_id,
                    "mesh_dag_str": code,
                })
        else:
            rows.append({
                "disease_name": disease_name,
                "mesh_id": mesh_id,
                "mesh_dag_str": "",
            })

    @staticmethod
    def dedupe_disease_rows(rows: list[dict]) -> list[dict]:
        deduped_rows = []
        seen = set()
        for row in rows:
            key = (row["mesh_id"], row["mesh_dag_str"])
            if key in seen:
                continue
            seen.add(key)
            deduped_rows.append(row)
        return deduped_rows

    def resolve_sequence_data(self, sequences=None, uniprot_ids=None):
        sequence_inputs = {
            normalize_sequence(sequence)
            for sequence in sequences or []
            if normalize_sequence(sequence)
        }
        uniprot_inputs = set(uniprot_ids or [])
        invalid_uniprot_ids = [
            uid for uid in uniprot_inputs if uid not in self.uniprot_to_sequence
        ]
        valid_uniprot_ids = [
            uid for uid in uniprot_inputs if uid in self.uniprot_to_sequence
        ]

        for uid in valid_uniprot_ids:
            sequence_inputs.add(self.uniprot_to_sequence[uid])

        return sequence_inputs, invalid_uniprot_ids

    def sequence_to_uniprot(self, sequence: str) -> str:
        normalized_sequence = normalize_sequence(sequence)
        return next(
            (uid for uid, stored_sequence in self.uniprot_to_sequence.items() if stored_sequence == normalized_sequence),
            "N/A",
        )

    @staticmethod
    def status_row(disease_name, mesh_id, mesh_dag, uniprot_id, sequence, smiles, status):
        return {
            "Disease_Name": disease_name,
            "MeSH_ID": mesh_id,
            "Mesh_DAG": mesh_dag,
            "UniProt_id": uniprot_id,
            "Sequence": sequence,
            "SMILES": smiles,
            "Status": status,
        }


def format_smiles_for_tsv(df: pd.DataFrame) -> pd.DataFrame:
    formatted_df = df.copy()
    formatted_df["SMILES"] = formatted_df["SMILES"].apply(
        lambda value: json.dumps(value) if isinstance(value, list) else value
    )
    return formatted_df


def run_inference(
    disease_names=None,
    mesh_ids=None,
    mesh_dag=None,
    sequences=None,
    uniprot_ids=None,
    num_generated: int = 25,
    output_file: str = "generated_SMILES.tsv",
) -> pd.DataFrame:
    setup_logging(output_file)
    generator = SMILESGenerator()
    df = generator.generate_smiles_data(
        list_of_disease_names=parse_csv_values(disease_names),
        list_of_mesh_ids=parse_csv_values(mesh_ids),
        list_of_mesh_dag=parse_csv_values(mesh_dag),
        list_of_sequences=parse_csv_values(sequences),
        list_of_uniprot_ids=parse_csv_values(uniprot_ids),
        num_generated=num_generated,
    )
    format_smiles_for_tsv(df).to_csv(output_file, sep="\t", index=False)
    logging.info(f"Generated SMILES saved to {output_file}")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate SMILES with DrugGen-2.")
    parser.add_argument("--disease-names", help="Comma-separated disease names.")
    parser.add_argument("--mesh-ids", help="Comma-separated MeSH IDs.")
    parser.add_argument("--mesh-dag", help="Comma-separated MeSH DAG codes.")
    parser.add_argument("--sequences", help="Comma-separated protein sequences.")
    parser.add_argument("--uniprot-ids", help="Comma-separated UniProt IDs.")
    parser.add_argument("--num-generated", type=int, default=25, help="Number of molecules per disease-protein pair.")
    parser.add_argument("--output-file", default="generated_SMILES.tsv", help="Output TSV path.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_inference(
        disease_names=args.disease_names,
        mesh_ids=args.mesh_ids,
        mesh_dag=args.mesh_dag,
        sequences=args.sequences,
        uniprot_ids=args.uniprot_ids,
        num_generated=args.num_generated,
        output_file=args.output_file,
    )


if __name__ == "__main__":
    main()
