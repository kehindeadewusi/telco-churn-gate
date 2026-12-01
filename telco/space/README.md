export MODEL_REPO_ID="your-username/your-model-repo"
export MODEL_REVISION="main"
# Only needed if your model repository is private:
export HF_TOKEN="hf_your_read_token_here"

run:
```sh
uv run app.py
```
```sh
python app.py
```

On GitHub Actions:

```yaml
      - name: Deploy Gradio App to Hugging Face Spaces
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
        run: |
          huggingface-cli upload \
            your-username/rf-classifier-demo \
            ./space \
            --repo-type space \
            --commit-message "CI: Deploy Gradio app for ${{ github.sha }}"
```
