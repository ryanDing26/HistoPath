caption_matching_prompts_with_labels = [
    "Match the whole slide image at `{path}` to the most appropriate label: normal tissue, benign lesion, malignant tumor.",
    "Perform zero-shot classification of the slide at `{path}` by selecting the best matching label from: hepatocellular carcinoma, fibrosis, cirrhosis, normal liver.",
    "Determine which label best describes the slide located at `{path}`: adenocarcinoma, squamous cell carcinoma, normal lung tissue.",
    "Classify the WSI at `{path}` by choosing the most relevant label from: high immune infiltration, low immune infiltration, necrosis, stromal tissue.",
    "Identify the most appropriate label for the slide at `{path}`: glioblastoma, astrocytoma, oligodendroglioma, normal brain.",
    "Assign a label to the whole slide image at `{path}` in a zero-shot manner: invasive carcinoma, ductal carcinoma in situ, fibroadenoma, normal breast tissue.",
    "Compare the slide at `{path}` to the following labels and select the most appropriate: inflamed tissue, fibrotic tissue, normal tissue.",
    "Perform label matching for the slide at `{path}` using zero-shot classification from: necrotic region, viable tumor, stromal region, normal tissue.",
    "Determine which of the given labels correspond to the slide at `{path}`: metastatic tumor, primary tumor, normal tissue.",
    "Match the histopathology slide at `{path}` to its most appropriate label: tumor-infiltrating lymphocytes, stromal cells, necrotic tissue, normal tissue.",
]

caption_matching_tools = {"prepare_wsi", "match_label", "run_python_repl"}

analysis_prompts = [
    "Analyze the whole slide image at `{path}`.",
    "Provide an analysis of the slide located at `{path}`.",
    "Examine the histopathology image found at `{path}`.",
    "Inspect the tissue slide at `{path}` and describe your findings.",
    "Review the slide image at `{path}` and summarize what it shows.",
    "Interpret the whole slide image stored at `{path}`.",
    "Analyze and describe the contents of the slide at `{path}`.",
    "Study the image at `{path}` and explain what you observe.",
    "Look at the slide from `{path}` and provide a detailed analysis.",
    "Evaluate the whole slide image located at `{path}`."
]

analysis_tools = {"prepare_wsi", "analyze_wsi", "run_python_repl"}

feature_prompts = [
    "Extract histomorphological features from the slide at `{path}` using uni, virchow, or virchow2.",
    "Generate embeddings and feature representations for `{path}` using chief or plip.",
    "Compute visual and contextual features from the WSI at `{path}` with phikon or midnight.",
    "Extract cellular and tissue-level features for the slide at `{path}` using hibou-l or hibou-b.",
    "Analyze `{path}` and produce slide-level feature vectors with h0-mini or h-optimus-1.",
    "Use gigapath or ctranspath to extract comprehensive morphological features from `{path}`.",
    "Generate patch-wise embeddings for the WSI at `{path}` using uni or virchow2.",
    "Extract slide-level descriptors and embeddings from `{path}` using chief, plip, or phikonv2.",
    "Compute high-level histology features from `{path}` using any of the listed models.",
    "Analyze the slide at `{path}` and output feature representations suitable for downstream tasks using hibou-b or h-Optimus-1.",
]

feature_tools = {"prepare_wsi", "feature_extraction", "run_python_repl"}

segmentation_prompts = [
    "Segment the tissue in the slide at `{path}` using grandqc or pathprofiler.",
    "Segment the different tissue regions in `{path}` using grandqc or pathprofiler.",
]

segmentation_tools = {"prepare_wsi", "segment_tissue", "run_python_repl"}