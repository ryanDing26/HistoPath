def prepare_wsi(image_path, return_tiles=False):
    """Prepares a Whole Slide Image (WSI) globally within the agent environment.

    Parameters
    ----------
    image_path: str
        Path to the whole slide image.
    return_tiles: bool


    Returns
    -------
    log: str
        Guideline of how to use the WSI object
    
    """
    import os
    from PIL import Image
    import lazyslide as zs
    from pathlib import Path
    from wsidata import open_wsi
    from datetime import datetime
    global wsi
    wsi = open_wsi(image_path)
    zs.pp.find_tissues(wsi)

    if return_tiles:
        tiles, tile_spec = zs.pp.tile_tissues(wsi, tile_px=224, return_tiles=return_tiles)
        slide_name = image_path.split('/')[-1].split('.svs')[0]
        tile_dir = Path(f"output/tiles/{slide_name}")
        tile_dir.mkdir(parents=True, exist_ok=True)
        for _, row in tiles.iterrows():
            tile_id = row["tile_id"]
            geometry = row["geometry"]  # shapely Polygon of the tile

            # Get top-left corner of the tile
            minx, miny, _, _ = geometry.bounds
            width = height = 224

            # Read the tile from WSI
            tile_img = wsi.read_region(int(minx), int(miny), width, height, tile_spec.ops_level)
            tile_img = Image.fromarray(tile_img)

            # Save as PNG
            tile_path = tile_dir / f"tile_{tile_id:05d}.png"
            tile_img.save(tile_path)
    else:
        zs.pp.tile_tissues(wsi, tile_px=224)
    zs.tl.tissue_props(wsi)
    log =f"""
Research Log: Whole Slide Image Captioning
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image Path: {os.path.basename(image_path)}
Slide Name: {image_path}

Preparation Steps:
1. Load in WSI at {image_path}
2. Segmented tissue using traditional computer vision approach
3. Tiled tissue into 224x224 patches (optionally saving them as separate PNG)
4. Calculated tissue-level properties of each tissue segment

Usage Guidelines:
- The variable wsi can be globally accessed to investigate examined tissue
- wsi["tissues"] contains a GeoDataFrame with tissue IDs mapping to their shape and other geometric properties
- wsi["tiles"] contains a mapping of tissue IDs to patch IDs mapping to their shape
- patch sizes can be changed via another called tile_tissue(image_path, patch_size) method within the toolkit

Output Files:
- output/tiles is a directory containing png images of tiled tissues ONLY if the return_tiles parameter was set to be true.
"""
    _initialized = True
    return log

def analyze_wsi(image_path, output_dir="./output"):
    """Provides metric-based analysis of a whole slide image."""
    import os
    import json
    import lazyslide as zs
    from datetime import datetime
    import matplotlib.pyplot as plt
    from lazyslide.plotting import WSIViewer
    from pathlib import Path
    log = ""

    if "wsi" not in globals():
        prepare_wsi(image_path)
    fig, axes = plt.subplots(2, 2, figsize=(18, 18))

    # Panel 1: Just tissue
    viewer1 = WSIViewer(wsi)
    viewer1.add_image()
    viewer1.show(ax=axes[0, 0])
    axes[0, 0].set_title('Original WSI')
    
    # Panel 2: Just contours
    viewer2 = WSIViewer(wsi)
    viewer2.add_contours(key='tissues')
    viewer2.show(ax=axes[0, 1])
    axes[0, 1].set_title('Tissue Mask')
    
    # Panel 3: Tissue with contours
    viewer3 = WSIViewer(wsi)
    viewer3.add_image()
    viewer3.add_contours(key='tissues')
    viewer3.show(ax=axes[1, 0])
    axes[1, 0].set_title('WSI with Tissue Mask')
    
    # Panel 4: Tissue with tile contours
    viewer4 = WSIViewer(wsi)
    viewer4.add_image()
    viewer4.add_contours(key='tiles')
    viewer4.show(ax=axes[1, 1])
    axes[1, 1].set_title('WSI with Tile Mask')

    plt.tight_layout()
    save_path = Path(f"{output_dir}/tissue_visualization.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # Get tissue polygons
    tissues = wsi['tissues']
    tiles = wsi['tiles']
    # Extract metrics
    metrics = {
        'num_tissue_regions': len(tissues),
        'total_tissue_area_um2': tissues.geometry.area.sum(),
        'mean_tissue_area_um2': tissues.geometry.area.mean(),
        'largest_tissue_area_um2': tissues.geometry.area.max(),
        'smallest_tissue_area_um2': tissues.geometry.area.min(),
        'num_tiles': len(tiles),
        'tiles_per_tissue': wsi['tiles']['tissue_id'].value_counts().to_dict(),
    }

    # Save the dictionary as JSON
    with open(f"{output_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    log = f"""
Research Log: Whole Slide Image Analysis
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image Path: {os.path.basename(image_path)}

Preparation Steps:
1. Load in WSI at {image_path}
2. Calculate WSI tile, tissue, and area-based feature from the WSI object
3. Output observations to the research log and separate JSON files.

Results:

Metrics
-------
{metrics}

Output Files:
- {output_dir}/metrics.json is a JSON file containing useful information about the given whole slide image
- {output_dir}/tissue_visualization.png is a plot containing the tissue alongside contours overlayed on top of the whole slide image.
    """
    return log

def caption_slide(image_path, output_dir="./output"):
    """Captions a Whole Slide Image (WSI) to describe its contents.
    
    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    output_dir: str, optional
        Directory to save output files (default: "./output")
        
    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import glob
    import timm
    import torch
    from PIL import Image
    import lazyslide as zs
    from pathlib import Path
    from datetime import datetime
    from transformers import AutoModel
    from timm.layers import SwiGLUPacked
    from timm.data import resolve_data_config
    from huggingface_hub import login, whoami
    from timm.data.transforms_factory import create_transform
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Step 1: Login to HuggingFace
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    hf_user = whoami()
    username = hf_user['name']

    # Step 2: Setup models and transforms
    virchow2 = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    virchow2 = virchow2.eval()
    virchow2 = virchow2.to(device)
    prism = AutoModel.from_pretrained('paige-ai/Prism', trust_remote_code=True)
    prism = prism.to(device)
    transforms = create_transform(**resolve_data_config(virchow2.pretrained_cfg, model=virchow2))

    
    tile_embeddings = []
    slide_name = image_path.split('/')[-1].split('.svs')[0]
    directory = Path(f"output/tiles/{slide_name}")
    if "wsi" not in globals() or not directory.exists():
        prepare_wsi(image_path, return_tiles=True)
    i = 0
    for file in directory.glob("*.png"):
        tile_img = Image.open(file)
        tile_tensor = transforms(tile_img).unsqueeze(0).to(device)
        output = virchow2(tile_tensor)
        class_token = output[:, 0]
        patch_tokens = output[:, 1:]
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
        tile_embeddings.append(embedding)
        i += 1
        if i % 10 == 0: print(f'{i} tiles processed')
        if i == 10: break

    # Step 4: Generate caption using latent representation and initial prompt
    tile_embeddings = torch.cat(tile_embeddings, dim=0).unsqueeze(0).to(device)
    print(tile_embeddings.shape)
    print('Captioning Slide')
    with torch.autocast(device, torch.float16), torch.inference_mode():
        reprs = prism.slide_representations(tile_embeddings)
        print(reprs.shape)
        genned_ids = prism.generate(
            key_value_states=reprs['image_latents'],
            do_sample=False,
            num_beams=5,
            num_beam_groups=1,
        )
        generated_caption = prism.untokenize(genned_ids)
    

    log = f"""
Research Log: Whole Slide Image Captioning
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image Path: {os.path.basename(image_path)}

Analysis Steps:
1. Logged into HuggingFace as {username}
2. Load in PRISM and Virchow2 models for encoding and captioning using device {device}
3. Initialized, processed, tiled, and encode slide file(s)
4. Generated the caption with "{prompt}" as initial prompt

Results:

Caption
-------
{generated_caption}

Outputs:
- Tiled patches of {slide_name} at output/tiles
- Caption generated at output/captions/{slide_name}.txt
- Tile embeddings at output/tile_embeddings/{slide_name}.txt
"""

    return log

def tile_tissue(image_path, patch_size, return_tiles=False, output_dir="./output"):
    """Tiles or retiles a tissue given a compatible patch size to adhere to task guidelines.
    
    Parameters
    ----------
    wsi_path: str
        Path to the whole slide image.
    patch_size: int
        Size of the tissue patches (square-shaped).
    return_tiles: bool
        Status of returning tiles as PNG files
        
    Returns
    -------
    log: str
        Updates made towards the whole slide image object.
    """
    import os
    from PIL import Image
    import lazyslide as zs
    from pathlib import Path
    from datetime import datetime
    from histopath.tool.pathology import prepare_wsi
    log = ""
    if "wsi" not in globals():
        prepare_wsi(image_path)
    slide_name = image_path.split('/')[-1].split('.svs')[0]
    if return_tiles:
        tiles, tile_spec = zs.pp.tile_tissues(wsi, tile_px=patch_size, return_tiles=return_tiles, key=f"tiles_{patch_size}")
        tile_dir = Path(f"output/tiles/{slide_name}")
        tile_dir.mkdir(parents=True, exist_ok=True)
        for _, row in tiles.iterrows():
            tile_id = row["tile_id"]
            geometry = row["geometry"]  # shapely Polygon of the tile

            # Get top-left corner of the tile
            minx, miny, _, _ = geometry.bounds
            width = height = 224

            # Read the tile from WSI
            tile_img = wsi.read_region(int(minx), int(miny), width, height, tile_spec.ops_level)
            tile_img = Image.fromarray(tile_img)

            # Save as PNG
            tile_path = tile_dir / f"tile_{tile_id:05d}.png"
            tile_img.save(tile_path)
    else:
        zs.pp.tile_tissues(wsi, tile_px=patch_size, key_added=f"tiles_{patch_size}")
    log = f"""
Research Log: Whole Slide Image Tiling
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image Path: {os.path.basename(image_path)}
Slide Name: {image_path}

Preparation Steps:
1. Load in WSI at {image_path}
2. Overwrite default tiling of 224x224 with {patch_size}x{patch_size} patches
3. Optionally return tile pngs in {output_dir}/tiles/{slide_name} if requested

Output Files:
- {output_dir}/tiles/{slide_name} is a directory containing the new tiled tissues in PNG format if requested.
    """
    return log


def segment_tissue(image_path, model='pathprofiler', output_dir="./output"):
    """Segment a tissue with a given segmentation model. Only use this if a user explicitly requests tiling a tissue using a particular segmentation model since prepare_wsi(image_path, return_tiles) already does tissue segmentation.

    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    model: str
        Model to perform tissue segmentation (default: "pathprofiler")
    output_dir: str
        Directory to save output files (default: "./output")
        
    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import lazyslide as zs
    from pathlib import Path
    from datetime import datetime
    import matplotlib.pyplot as plt
    from lazyslide.plotting import WSIViewer
    
    if model not in {"pathprofiler", "grandqc"}:
        return "Operation failed, supported models for this tool are pathprofiler and grandqc"
        
    if "wsi" not in globals():
        prepare_wsi(image_path)
        
    zs.seg.tissue(wsi, model=model, key_added=f"tissues_{model}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # Panel 1: Just tissue
    viewer1 = WSIViewer(wsi)
    viewer1.add_image()
    viewer1.show(ax=axes[0])
    axes[0].set_title('Original WSI')

    # Panel 2: Tissue with new segment
    viewer2 = WSIViewer(wsi)
    viewer2.add_image()
    viewer2.add_contours(key=f'tissues_{model}')

    viewer2.show(ax=axes[1])
    axes[1].set_title(f'WSI with {model} tissue mask')

    plt.tight_layout()
    save_path = Path(f"{output_dir}/{model}_tissue_visualization.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    log = f"""
Research Log: Whole Slide Image Deep Learning Segmentation
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image Path: {os.path.basename(image_path)}
Slide Name: {image_path}

Preparation Steps:
1. Load in WSI at {image_path}
2. Segment WSI using the {model} tissue segmentation model
3. Produce visualization of the new segmentation 

Usage Guidelines:
- wsi["{model}_tissues"] contains the new tissue segment

Output Files:
- {output_dir}/{model}_tissue_visualization.png contains plots showing side-by-side comparison with the tissue and new segment.
    """
    return log

def feature_extraction(image_path, model="plip", output_dir="./output"):
    """Generate a feature embedding of a whole slide image (WSI) for downstream tasks.

    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    model: str
        Model to perform feature extraction with (default: "plip")
    output_dir: str
        Directory to save output files (default: "./output")

    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import numpy as np
    import lazyslide as zs
    from datetime import datetime
    from huggingface_hub import login, whoami
    from histopath.tool.pathology import prepare_wsi
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    hf_user = whoami()
    username = hf_user['name']
    supported_models = {"chief", "plip", "uni", "uni2", "virchow2", "virchow", "uni", "midnight", "phikon", "phikonv2", "hibou-l", "hibou-b", "h0-mini", "h-optimus-0", "h-optimus-1", "ctranspath", "gigapath"}
    if model not in supported_models:
        return f"Tool called with unsupported model. Please try again with any of the supported models: {supported_models}"
        
    if "wsi" not in globals():
        prepare_wsi(image_path)
        
    features = zs.tl.feature_extraction(wsi, model=model)
    np.save(f"{output_dir}/features.npy", features)
    log = f"""
Research Log: Whole Slide Image Feature Extraction
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image: {os.path.basename(image_path)}

Analysis Steps:
1. Logged in as user {username} to HuggingFace
2. Loaded WSI at {image_path}
3. Performed tile-level feature extraction
4. Stored features at {output_dir}/features.npz

Usage Guidelines:
- wsi['{model}_tiles'] provides access to the AnnData object storing the features you generated

Output Files:
- {output_dir}/features.npz is a NumPy formatted file that stores the tile-level features extracted by the WSI
    """
    return log

def segment_cells(image_path, model="instanseg", output_dir="./output"):
    """Performs cellular segmentation on a Whole Slide Image (WSI).

    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    model: str
        Model to perform cellular segmentation with (default: "instanseg")
    output_dir: str
        Directory to save output files (default: "./output")
    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import lazyslide as zs
    from pathlib import Path
    from datetime import datetime
    import matplotlib.pyplot as plt
    from lazyslide.plotting import WSIViewer
    from huggingface_hub import login, whoami
    from histopath.tool.pathology import prepare_wsi, tile_tissue
    
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    hf_user = whoami()
    username = hf_user['name']
    if model not in {"instanseg", "cellpose"}:
        return f"Tool called with unsupported model. Please try again with model instanseg or cellpose."
    if "wsi" not in globals():
        prepare_wsi(image_path)
    if "tiles_512" not in wsi:
        tile_tissue(image_path, 512)
    zs.seg.cells(wsi, tile_key="tiles_512")

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # Panel 1: Just tissue
    viewer1 = WSIViewer(wsi)
    viewer1.add_image()
    viewer1.show(ax=axes[0])
    axes[0].set_title('Original WSI')

    # Panel 2: Tissue with cell segments
    viewer2 = WSIViewer(wsi)
    viewer2.add_image()
    viewer2.add_contours(key=f'cells')
    viewer2.show(ax=axes[1])
    axes[1].set_title(f'WSI with cell mask')
    
    plt.tight_layout()
    save_path = Path(f"{output_dir}/{model}_cell_segment.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    log = f"""
Research Log: Whole Slide Image Cell Segmentation
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image: {os.path.basename(image_path)}

Analysis Steps:
1. Logged in as user {username} to HuggingFace (in case of using gated model)
2. Loaded WSI at {image_path} and tiled tissue into 512x512 regions
3. Performed cellular segmentation using {model} model.
4. Generated visualization at {output_dir}/{model}_cell_segment.png

Usage Guidelines:
- wsi['cells'] provides polygons of segmented cells.

Output Files:
- {output_dir}/{model}_cell_segment.png is a plot containing the cell mask with respect to the WSI.
    """
    
    return log

def segment_cell_types(image_path, output_dir="./output"):
    """Perform cellular segmentation and type classification. Currently only supports NuLite.

    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    output_dir: str
        Directory to save output files (default: "./output")

    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import lazyslide as zs
    from pathlib import Path
    from datetime import datetime
    import matplotlib.pyplot as plt
    from lazyslide.plotting import WSIViewer
    from huggingface_hub import login, whoami
    from histopath.tool.pathology import prepare_wsi, tile_tissue
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    hf_user = whoami()
    username = hf_user['name']
    if "wsi" not in globals():
        prepare_wsi(image_path)
        
    if "tiles_1024" not in wsi:
        tile_tissue(image_path, 1024)
    
    zs.seg.cell_types(wsi, tile_key="tiles_1024")

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # Panel 1: Just tissue
    viewer1 = WSIViewer(wsi)
    viewer1.add_image()
    viewer1.show(ax=axes[0])
    axes[0].set_title('Original WSI')

    # Panel 2: Tissue with cell segments
    viewer2 = WSIViewer(wsi)
    viewer2.add_image()
    viewer2.add_contours(key=f'cell_types')
    viewer2.show(ax=axes[1])
    axes[1].set_title(f'WSI with cell and type mask')
    
    plt.tight_layout()
    save_path = Path(f"{output_dir}/{model}_cell_types_segment.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    log = f"""
Research Log: Whole Slide Image Cell Type Segmentation
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image: {os.path.basename(image_path)}

Analysis Steps:
1. Logged in as user {username} to HuggingFace (in case of using gated model)
2. Loaded WSI at {image_path} and tiles tissues into 1024x1024 regions
3. Performed cellular segmentation using NuLite model.
4. Generated visualization at {output_dir}/{model}_cell_types_segment.png

Usage Guidelines:
- wsi['cell_types'] provides polygons of segmented cells.

Output Files:
- {output_dir}/{model}_cell_types_segment.png is a plot containing the cell mask with respect to the WSI.
    """
    return log

def match_label(image_path, labels, output_dir="./output"):
    """Performs Zero-Shot Classification for Whole Slide Images (WSIs) to match a label to a slide.

    Parameters
    ----------
    image_path: str
        Path to the whole slide image file.
    labels: list
        Labels of the classes to perform zero-shot classification
    output_dir: str
        Directory to save output files (default: "./output")
    
    Returns
    -------
    log: str
        Research log summarizing analysis and results
    """
    import os
    import pandas as pd
    import numpy as np
    import lazyslide as zs
    from datetime import datetime
    from huggingface_hub import login, whoami
    from histopath.tool.pathology import prepare_wsi
    # login to huggingface; zero shot via LazySlide only possible with gated models
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    hf_user = whoami()
    username = hf_user['name']
    
    if "wsi" not in globals():
        print('i am here')
        prepare_wsi(image_path)
    
    features = zs.tl.feature_extraction(wsi, "virchow")
    np.save(f"{output_dir}/features.npz", features)
    zs.tl.feature_aggregation(wsi, feature_key="virchow", encoder="prism", device="cpu")
    results = zs.tl.zero_shot_score(wsi, labels, feature_key="virchow_tiles")
    results.to_csv(f"{output_dir}/scores.csv", index=False)
    log = f"""
Research Log: Zero-Shot Classification
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Image: {os.path.basename(image_path)}

Analysis Steps:
1. Logged in as user {username} to HuggingFace
2. Loaded in WSI at {image_path}
3. Extracted and aggregated tile-level feature to produce a slide-level representation.
4. Perform zero-shot scoring with given labels and generated 


Results:
{results}

Output Files:
- {output_dir}/scores.csv contains the zero-shot scores extracted
"""
    return log