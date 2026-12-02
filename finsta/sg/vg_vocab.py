"""Visual Genome label spaces used by the open-vocabulary DSG backend.

``VG150_OBJECTS`` / ``VG50_PREDICATES`` are the standard VG-150 split (Xu et al. 2017) used by
Neural-MOTIFS / Scene-Graph-Benchmark, i.e. the label space of the FasterRCNN + MOTIFS parser
adopted in the paper.  ``VG_ATTRIBUTES`` is a compact list of frequent VG attributes.
"""

VG150_OBJECTS = [
    "airplane", "animal", "arm", "bag", "banana", "basket", "beach", "bear", "bed", "bench", "bike",
    "bird", "board", "boat", "book", "boot", "bottle", "bowl", "box", "boy", "branch", "building",
    "bus", "cabinet", "cap", "car", "cat", "chair", "child", "clock", "coat", "counter", "cow", "cup",
    "curtain", "desk", "dog", "door", "drawer", "ear", "elephant", "engine", "eye", "face", "fence",
    "finger", "flag", "flower", "food", "fork", "fruit", "giraffe", "girl", "glass", "glove", "guy",
    "hair", "hand", "handle", "hat", "head", "helmet", "hill", "horse", "house", "jacket", "jean",
    "kid", "kite", "lady", "lamp", "laptop", "leaf", "leg", "letter", "light", "logo", "man", "men",
    "motorcycle", "mountain", "mouth", "neck", "nose", "number", "orange", "pant", "paper", "paw",
    "people", "person", "phone", "pillow", "pizza", "plane", "plant", "plate", "player", "pole",
    "post", "pot", "racket", "railing", "rock", "roof", "room", "screen", "seat", "sheep", "shelf",
    "shirt", "shoe", "short", "sidewalk", "sign", "sink", "skateboard", "ski", "skier", "sneaker",
    "snow", "sock", "stand", "street", "surfboard", "table", "tail", "tie", "tile", "tire", "toilet",
    "towel", "tower", "track", "train", "tree", "truck", "trunk", "umbrella", "vase", "vegetable",
    "vehicle", "wave", "wheel", "window", "windshield", "wing", "wire", "woman", "zebra",
]

VG50_PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind", "belonging to",
    "between", "carrying", "covered in", "covering", "eating", "flying in", "for", "from",
    "growing on", "hanging from", "has", "holding", "in", "in front of", "laying on", "looking at",
    "lying on", "made of", "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on", "standing on", "to", "under",
    "using", "walking in", "walking on", "watching", "wearing", "wears", "with",
]

VG_ATTRIBUTES = [
    "white", "black", "blue", "green", "red", "brown", "yellow", "gray", "orange", "pink", "purple",
    "silver", "gold", "tan", "dark", "light", "wooden", "metal", "glass", "plastic", "concrete",
    "stone", "brick", "leather", "large", "small", "big", "little", "tall", "short", "long", "round",
    "square", "striped", "plaid", "spotted", "dirty", "clean", "wet", "dry", "open", "closed",
    "empty", "full", "standing", "sitting", "walking", "running", "parked", "moving", "flying",
    "smiling", "young", "old", "bald", "cloudy", "sunny", "bright", "shiny", "colorful", "leafy",
    "bare", "grassy", "sandy", "snowy", "lit", "painted", "fluffy", "furry", "curly", "blond",
    "framed", "hanging", "folded", "sliced", "cooked", "fresh", "ripe", "wavy", "calm", "busy",
]

PERSON_LIKE = {"man", "woman", "person", "people", "boy", "girl", "child", "kid", "lady", "guy",
               "men", "player", "skier"}
CLOTHING = {"shirt", "jacket", "coat", "hat", "cap", "helmet", "jean", "pant", "short", "shoe",
            "sneaker", "boot", "sock", "glove", "tie"}
BODY_PARTS = {"arm", "hand", "head", "ear", "eye", "face", "finger", "hair", "leg", "mouth", "neck",
              "nose", "paw", "tail", "wing", "trunk"}
RIDEABLE = {"horse", "bike", "motorcycle", "skateboard", "surfboard", "ski", "board", "elephant",
            "boat", "bus", "train", "vehicle", "car", "truck"}
SITTABLE = {"bench", "chair", "seat", "bed", "table", "desk", "counter", "rock", "beach", "street",
            "sidewalk", "snow", "toilet"}
HOLDABLE = {"cup", "bottle", "phone", "racket", "umbrella", "bag", "book", "paper", "kite", "glass",
            "plate", "bowl", "fork", "banana", "fruit", "food", "pizza", "orange", "laptop", "box",
            "basket", "board", "flower", "vegetable", "handle"}
EDIBLE = {"banana", "fruit", "food", "pizza", "orange", "vegetable"}
VEHICLE_SURFACE = {"street", "sidewalk", "track", "snow", "beach"}
