# run_all_models.py
import os
import traceback


try:
    from main import get_model, get_dataloader  # Import core functions from main.py
    IN_PROCESS = True  #this line of code is to mark that in process execution is possible
except Exception:
    IN_PROCESS = False  # If import fails then we will fallback to subprocess execution

# code for In Process Execution
if IN_PROCESS:
    import torch
    from Training.evaluator import Evaluator  # Custom evaluator for models

    # List of all 12 datasets
    DATASETS = [
        "mnist", "cifar", "mvtec", "ksdd",
        "svhn", "kolektor", "crackforest", "dagm",
        "btad", "tinyimagenet", "fashionmnist", "stl10"
    ]
    # List of models to run
    MODELS = ["cae", "vae", "ganomaly", "perceptual", "hybrid", "patchcore", "padim"]

    ROOT_DATA = "./data"  # Base folder for where datasets are stored
    OUTPUT_DIR = "outputs"  # Where model outputs or evaluation like metrics and images are saved
    BATCH_SIZE = 32  # Batch size for dataloaders is equal to 32
    EPOCHS = 5 # number of training epochs
    TARGET_SIZE = (28, 28)  # the efault resize for images;

    # Function to run a single dataset and model combination in process
    def run_in_process(dataset_name, model_name):
        print(f"\n=== RUNNING {model_name.upper()} ON {dataset_name.upper()} (in-process) ===")

        # code to load both the training and testing dataloaders
        dataloader_train, in_ch = get_dataloader(
            dataset_name,
            batch_size=BATCH_SIZE,
            target_size=TARGET_SIZE,
            root_dir=ROOT_DATA,
            split="train",
            max_batches=5
        )
        dataloader_test, _ = get_dataloader(# testing dataloaders
            dataset_name,
            batch_size=BATCH_SIZE,
            target_size=TARGET_SIZE,
            root_dir=ROOT_DATA,
            split="test",
            max_batches=5
        )

        #if training loader unavailable or missing then skip
        if dataloader_train is None:
            print(f"Skipping {dataset_name}: train loader not available")
            return None

        # Instantiate model from main.py file
        model = get_model(
            model_name,
            in_channels=in_ch,
            device=("cuda" if torch.cuda.is_available() else "cpu")
        )

        # PatchCore or PaDiM requires fitting on data instead of training like other model
        if model_name in ("patchcore", "padim"):
            try:
                model.fit(dataloader_train) #code here is saying that it should try fitting using dataloader
            except Exception:
                try:
                    model.fit(dataloader_train.dataset)
                except Exception:
                    pass   # Ignore failures if any

        # Autoencoder models used for quick training
        if model_name in ("cae", "vae", "ganomaly", "perceptual", "hybrid"):
            try:
                from Training.trainer import Trainer # Importing trainer
                trainer = Trainer(
                    model,
                    dataloader_train,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                    model_type=model_name,
                    output_dir=OUTPUT_DIR
                )
                trainer.train(epochs=1)# running epochs once for quick training pass
            except Exception:
                pass  # Ignore training failures if any

        # Evaluate
        eval_loader = dataloader_test if dataloader_test is not None else dataloader_train
        evaluator = Evaluator(
            model,
            eval_loader,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            model_type=model_name,
            output_dir=os.path.join(OUTPUT_DIR, f"{dataset_name}_{model_name}")
        )
        metrics = evaluator.evaluate()  # line of code to run evaluation and return metrics
        return metrics

    # Main for loop used to run over all datasets and models
    def main():
        results = {} # place to store the evaluation results
        for ds in DATASETS:
            results[ds] = {}
            for m in MODELS:
                try:
                    metrics = run_in_process(ds, m) #code to run evaluation
                    results[ds][m] = metrics #code to Store metrics
                except Exception as e:
                    print(f"ERROR running {m} on {ds}: {e}")  # If any error occurs then print the print statement and store nothing
                    traceback.print_exc()
                    results[ds][m] = None

        # Print summary of all the models that was run
        print("\n=== FINAL RESULTS ===")
        for ds, v in results.items():
            print(f"\nDataset: {ds.upper()}")
            for mod, met in v.items():
                if met is None:
                    status = "FAILED" #code to show failure if metrics missing or failed
                else:
                    status = f"AUROC={met.get('AUROC')}" #code to extract AUROC metric
                print(f"  {mod.upper():15} : {status}")

    if __name__ == "__main__":# code to run main
        main()

# FALLBACK SUBPROCESS EXECUTION IF IN PROCESS FAILS
else:
    import sys
    import subprocess

    # List of same models and datasets for subprocess fallback
    AE_MODELS = ["cae", "vae", "ganomaly", "perceptual", "hybrid", "patchcore", "padim"]
    AE_DATASETS = [
        "mnist", "cifar", "mvtec", "ksdd",
        "svhn", "kolektor", "crackforest", "dagm",
        "btad", "tinyimagenet", "fashionmnist", "stl10"
    ]

    BATCH_SIZE = 32
    EPOCHS = 5
    MAX_BATCHES = 5
    TARGET_SIZE = [28, 28]
    OUTPUT_DIR = "outputs"
    PYTHON = sys.executable  # Path to current Python interpreter

    # Function to run main.py via subprocess
    def run_main(dataset, model):
        dataset_root = os.path.join("./data", dataset.lower())
        cmd = [
            PYTHON, "main.py",
            "--datasets", dataset,
            "--model", model,
            "--batch_size", str(BATCH_SIZE),
            "--epochs", str(EPOCHS),
            "--target_size", str(TARGET_SIZE[0]), str(TARGET_SIZE[1]),
            "--output_dir", OUTPUT_DIR,
            "--max_batches", str(MAX_BATCHES),
            "--root_dir", dataset_root
        ]
        print("\nRunning:", " ".join(cmd))# Print command to show is running
        try:
            subprocess.run(cmd, check=True)# code to execute command
        except subprocess.CalledProcessError as e:
            print(f"ERROR: run_main failed for dataset={dataset}, model={model} -> {e}")

    if __name__ == "__main__":
        for model in AE_MODELS:
            for dataset in AE_DATASETS:
                run_main(dataset, model)
