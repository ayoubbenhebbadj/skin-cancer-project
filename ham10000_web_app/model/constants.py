"""Constants taken from the training notebook (Skin_Cancer_training_notebook.ipynb).

Nothing here is a guess: each value is traceable to notebook code or saved output.
"""

# Output order used in training (notebook cell 80: classes / class_to_idx).
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Dataset category definitions (HAM10000, Tschandl et al. 2018). Descriptions are
# deliberately neutral: a category is not a diagnosis and not a statement of safety.
CLASS_INFO = {
    "akiec": ("Actinic keratoses / intraepithelial carcinoma",
              "Rough, scaly sun-related lesions, including carcinoma in situ (Bowen's disease)."),
    "bcc": ("Basal cell carcinoma",
            "A common epithelial skin cancer arising from basal cells."),
    "bkl": ("Benign keratosis-like lesions",
            "Group covering solar lentigines, seborrheic keratoses and lichen-planus-like keratoses."),
    "df": ("Dermatofibroma",
           "A firm fibrous skin nodule."),
    "mel": ("Melanoma",
            "A cancer of the pigment-producing cells (melanocytes)."),
    "nv": ("Melanocytic nevi",
           "Common moles formed by melanocytes."),
    "vasc": ("Vascular lesions",
             "Group covering angiomas, angiokeratomas, pyogenic granulomas and haemorrhage."),
}

# Evaluation preprocessing = ConvNeXt_Tiny_Weights.DEFAULT.transforms()
# (notebook cell 80: val_transform = weights.transforms(); used for val and test in cell 84).
RESIZE_SIZE = 236
CROP_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_CLASSES = len(CLASSES)

# Image counts per split (saved output of notebook cells 152 / 162). Splits are
# grouped by lesion_id; train/val/test lesion overlap was verified to be 0.
SPLIT_COUNTS = {
    "train": {"akiec": 230, "bcc": 358, "bkl": 772, "df": 89, "mel": 782, "nv": 4796, "vasc": 89},
    "val":   {"akiec": 63,  "bcc": 67,  "bkl": 159, "df": 17, "mel": 185, "nv": 935,  "vasc": 32},
    "test":  {"akiec": 34,  "bcc": 89,  "bkl": 168, "df": 9,  "mel": 146, "nv": 974,  "vasc": 21},
}
SPLIT_LESIONS = {"train": 5335, "val": 1068, "test": 1067}
