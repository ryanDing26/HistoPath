description = [
    {
        "description": "Prepares a Whole Slide Image (WSI) globally within the agent environment",
        "name": "prepare_wsi",
        "optional_parameters": [
            {
                "default": False,
                "description": "Whether to save tiles as separate PNG files",
                "name": "return_tiles",
                "type": "bool"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Provides metric-based analysis of a whole slide image",
        "name": "analyze_wsi",
        "optional_parameters": [
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Tiles or retiles a tissue given a compatible patch size to adhere to task guidelines",
        "name": "tile_tissue",
        "optional_parameters": [
            {
                "default": False,
                "description": "Status of returning tiles as PNG files",
                "name": "return_tiles",
                "type": "bool"
            },
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image",
                "name": "image_path",
                "type": "str"
            },
            {
                "default": None,
                "description": "Size of the tissue patches (square-shaped)",
                "name": "patch_size",
                "type": "int"
            }
        ]
    },
    {
        "description": "Segment a tissue with a given segmentation model",
        "name": "segment_tissue",
        "optional_parameters": [
            {
                "default": "pathprofiler",
                "description": "Model to perform tissue segmentation (supported: pathprofiler, grandqc)",
                "name": "model",
                "type": "str"
            },
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Generate a feature embedding of a whole slide image (WSI) for downstream tasks",
        "name": "feature_extraction",
        "optional_parameters": [
            {
                "default": "plip",
                "description": "Model to perform feature extraction with (supported: chief, plip, uni, uni2, virchow2, virchow, midnight, phikon, phikonv2, hibou-l, hibou-b, h0-mini, h-optimus-0, h-optimus-1, ctranspath, gigapath)",
                "name": "model",
                "type": "str"
            },
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Performs Zero-Shot Classification for Whole Slide Images (WSIs) to match a label to a slide",
        "name": "match_label",
        "optional_parameters": [
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            },
            {
                "default": None,
                "description": "Labels of the classes to perform zero-shot classification",
                "name": "labels",
                "type": "list"
            }
        ]
    },
    {
        "description": "Perform cellular segmentation and type classification. Currently only supports NuLite",
        "name": "segment_cell_types",
        "optional_parameters": [
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Performs cellular segmentation on a Whole Slide Image (WSI)",
        "name": "segment_cells",
        "optional_parameters": [
            {
                "default": "instanseg",
                "description": "Model to perform cellular segmentation with",
                "name": "model",
                "type": "str"
            },
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            }
        ]
    },
    {
        "description": "Captions a Whole Slide Image (WSI) to describe its contents using Virchow2 and PRISM models",
        "name": "caption_slide",
        "optional_parameters": [
            {
                "default": "./output",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str"
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the whole slide image file",
                "name": "image_path",
                "type": "str"
            }
        ]
    }
]