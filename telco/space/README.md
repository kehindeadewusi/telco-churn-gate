The app serves the Telco churn model. `MODEL_SOURCE` selects where it comes from.

| Variable | Default | Used when |
|---|---|---|
| `MODEL_SOURCE` | `local` | `local` or `hf` |
| `MODEL_REPO_ID` | none (required) | `hf` |
| `MODEL_REVISION` | `main` | `hf` |
| `MODEL_FILENAME` | `model.skops` | `hf` |
| `HF_TOKEN` | none | `hf`, private repos only |

Run with the local model (after `telco orchestrate` and `telco model`), from the
repository root:

```sh
uv run python telco/space/app.py
```

Run with a model from the Hugging Face Hub:

```sh
MODEL_SOURCE=hf MODEL_REPO_ID=<owner>/<repo> uv run python telco/space/app.py
```

On a Space, set `MODEL_SOURCE=hf` and `MODEL_REPO_ID` in the Space settings.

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
