"""
This script is used to deploy a Gradio app to Hugging Face Spaces. 
It uploads the contents of the "space/" folder to the specified repository on Hugging Face. 

The "HF_TOKEN" environment variable with your Hugging Face API token before running this script.
TODO: Move to cli and add a command to deploy the Gradio app to Hugging Face Spaces.
"""
import os

from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path="space/",
    repo_id="your-org/my-gradio-app",
    repo_type="space",
    commit_message="CI: Deploy updated Gradio app",
)
