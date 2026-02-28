from datasets import load_dataset

def load_custom_dataset(file_path):
    dataset = load_dataset("text", data_files={"train": file_path})
    return dataset