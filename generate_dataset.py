"""
Generate a synthetic dataset of 2500 eco-friendly and non-eco-friendly product descriptions.
Run this script once to create dataset.csv before training.
"""

import pandas as pd
import random

eco_templates = [
    "Made from 100% organic {mat}, biodegradable and compostable, zero-waste packaging",
    "Reusable {item} crafted from sustainable bamboo, BPA-free and eco-certified",
    "Recycled {mat} construction, FSC certified, plastic-free packaging, carbon neutral",
    "Natural {mat} material, plant-based dyes, sustainably sourced from renewable forests",
    "Biodegradable {item} made with organic cotton, free from synthetic chemicals",
    "Eco-friendly {item} using recycled ocean plastic, supports ocean cleanup initiatives",
    "100% vegan and cruelty-free {item}, packaged in recycled cardboard, zero plastic",
    "Compostable {item} made from plant starch, biodegradable within 90 days",
    "Solar-powered production, made from upcycled {mat}, fair trade certified",
    "Organic {mat} {item}, GOTS certified, free of pesticides and harmful chemicals",
    "Sustainable {mat} fibers, energy-efficient manufacturing, minimal carbon footprint",
    "Handmade from natural {mat}, supporting local artisans with eco-conscious practices",
    "Plant-based {item} with biodegradable packaging, non-toxic and earth-friendly",
    "Renewable {mat} material, water-saving production process, zero landfill policy",
    "Certified organic {mat}, produced using clean energy, reusable and long-lasting",
]

non_eco_templates = [
    "Made from virgin plastic {item}, single-use disposable, synthetic materials",
    "{item} constructed with non-recyclable PVC, contains harmful chemical additives",
    "Petroleum-based {mat} product, heavy plastic packaging, non-biodegradable",
    "Single-use plastic {item}, polystyrene foam packaging, contains BPA",
    "Synthetic rubber {item}, manufactured using coal-powered facilities, non-recyclable",
    "Non-biodegradable plastic {mat}, toxic dyes used in production, excess packaging",
    "Cheap plastic {item}, packaged in layers of non-recyclable mixed plastics",
    "{item} made with polyester and nylon blend, fast fashion, disposable use",
    "Aerosol {item} with CFC propellants, non-recyclable metal casing, toxic chemicals",
    "Laminated plastic {mat}, heat-sealed single-use, petroleum-derived components",
    "Synthetic fragrance {item}, microplastic beads, chemical preservatives",
    "Foam-filled plastic {item}, non-compostable, releases toxic gases when incinerated",
    "PVC-coated {mat} material, lead-based pigments, heavy metal contaminants",
    "Disposable {item} with mixed material construction making recycling impossible",
    "Mass-produced plastic {item}, uses rare earth metals, short product lifespan",
]

eco_materials = ["bamboo", "cotton", "hemp", "linen", "cork", "wood", "jute", "wool", "paper", "glass"]
eco_items = ["toothbrush", "water bottle", "tote bag", "lunch box", "straw", "soap bar", "shampoo bar", "notebook", "cutlery set", "face cloth"]

non_eco_materials = ["plastic", "polyester", "nylon", "PVC", "foam", "acrylic", "synthetic rubber", "polystyrene"]
non_eco_items = ["container", "wrapper", "bag", "bottle", "packaging", "cup", "spoon", "plate", "straw", "sachet"]

random.seed(42)
data = []

for _ in range(1250):
    tmpl = random.choice(eco_templates)
    mat = random.choice(eco_materials)
    item = random.choice(eco_items)
    desc = tmpl.format(mat=mat, item=item)
    data.append({"description": desc, "label": 1})

for _ in range(1250):
    tmpl = random.choice(non_eco_templates)
    mat = random.choice(non_eco_materials)
    item = random.choice(non_eco_items)
    desc = tmpl.format(mat=mat, item=item)
    data.append({"description": desc, "label": 0})

df = pd.DataFrame(data).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("dataset.csv", index=False)
print(f"Dataset created: {len(df)} samples")
print(df["label"].value_counts())
