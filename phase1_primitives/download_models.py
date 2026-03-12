import modal
import os

app = modal.App("model-downloader")

# Connect to the *existing* remote volume
vol = modal.NetworkFileSystem.from_name("neurosymbolic-models-vol")

# Define the local directory where models will be saved
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "trained_models")

@app.function(network_file_systems={"/data": vol})
def download_all_models():
    """
    Reads all .pt files from the remote volume and returns their content.
    """
    models = {}
    print("Reading model files from remote volume...")
    for filename in os.listdir("/data"):
        if filename.endswith(".pt"):
            print(f"- Reading {filename}...")
            with open(os.path.join("/data", filename), "rb") as f:
                models[filename] = f.read()
    print("Finished reading.")
    return models

@app.local_entrypoint()
def main():
    """
    Calls the remote function and saves the returned models to a local directory.
    """
    # Create the local directory if it doesn't exist
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
    print(f"Saving models to local directory: {LOCAL_MODEL_DIR}")

    # Fetch the model data from the remote volume
    model_data = download_all_models.remote()

    # Write each model file to the local disk
    for filename, content in model_data.items():
        local_path = os.path.join(LOCAL_MODEL_DIR, filename)
        with open(local_path, "wb") as f:
            f.write(content)
        print(f"- Saved {filename}")
    
    print("\nDownload complete.")

