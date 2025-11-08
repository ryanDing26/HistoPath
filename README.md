# Histopathology Agent

LLM-based Histopathology Analysis Assistant for whole slide image analysis and aging research

## Features
- 📸 Whole Slide Image (WSI) Analytics
- 🔍 Cell and Tissue Segmentation
- 🏷️ Zero-Shot Classification
- 📊 Quantitative Analysis

## Environment Variables
Set these in your Hugging Face Spaces secrets:
- `HUGGINGFACE_ACCESS_TOKEN`: For accessing gated models
- `ANTHROPIC_API_KEY`: For Claude LLM models by default
- `GRADIO_PASSWORD`: For using the prototype web application

Also, setup a conda environment:
```bash
conda create -n histopathology_agent
conda activate histopathology_agent
pip install -r requirements.txt
```

Finally, create the necessary directories depending on your use case:
`logs/` for running the benchmark (see below)
`output/` for storing agent outputs

## Additional Info
- `python benchmark.py` provides an easy-to-run notebook to run reported benchmarks
- `demo.ipynb` provides the sample demo used in the video
- 
## Future Work
- Web application to become fully code-free! Currently available locally with `python app.py`