import config as Config
from train_model import train_model
import time

def run_ensemble():
    seeds = Config.ENSEMBLE_SEEDS
    num_models = len(seeds)
    print(f"   STARTING ENSEMBLE TRAINING ({num_models} MODELS)   ")
    print(f"Seeds: {seeds}")

    total_start = time.time()

    for i, seed in enumerate(seeds):
        print(f"\n>> [Model {i + 1}/{num_models}] Training with Seed {seed}...")
        train_model(model_idx=i, seed=seed)

        print(f">> [Model {i + 1}/{num_models}] Complete.\n")
        print("-" * 50)

    total_duration = time.time() - total_start
    print(f"\n=== Ensemble Training Finished in {total_duration / 60:.1f} minutes. ===")

if __name__ == "__main__":
    run_ensemble()