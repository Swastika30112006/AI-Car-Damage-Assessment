# Vehicle Damage & Component Dataset Inventory

## 1. Overview and Candidate Datasets

This inventory details candidate datasets for vehicle damage detection, component segmentation, and insurance estimation.

| Dataset Name | Source / Provider | License | Total Images | Damage / Part Classes | Annotation Format | YOLO-Seg Compatible | Suitable Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Car Damage Segmentation (v07lz v2)** *(Current)* | Roboflow Universe (`car-damage-ymlgz`) | CC BY 4.0 | 778 (662 train, 78 val, 38 test) | Dent, Scratch | YOLOv8/26 Polygon Masks | Yes (Native) | Active Baseline Model Training & Validation |
| **CarDD (Car Damage Detection)** | Academic (IEEE T-ITS 2023) / GitHub | Academic / Research Only | 4,000 images, 9,000+ instances | Dent, Scratch, Crack, Glass Shatter, Lamp Broken, Flat Tire | COCO JSON / VOC XML | Convertible via script | Extended Multi-Class Benchmark |
| **Car Parts Segmentation** | Roboflow Universe (`car-parts`) | CC BY 4.0 | 3,800+ images | Front Bumper, Rear Bumper, Bonnet, Doors, Fenders, Windshield, Lamps, Wheels | YOLO Polygon Masks | Yes (Native) | Component Detection & Spatial Overlap Mapping |

---

## 2. Trainability Analysis of Proposed Damage Categories

| Proposed Category | Trainable in Current / Public Datasets? | Technical Assessment & Strategy |
| :--- | :--- | :--- |
| **Dent** | **Yes (Trainable)** | Supported in current active dataset and CarDD with polygon segmentation masks. |
| **Deep Dent** | **No (Not discrete class)** | No public dataset has a distinct "deep dent" class. Handled dynamically via contour depth / area severity scoring. |
| **Scratch** | **Yes (Trainable)** | Supported in current active dataset and CarDD. High sensitivity required for thin scratches. |
| **Deep Scratch / Paint Peeling** | **Partially (Rule-guided)** | Evaluated via scratch area and intensity variance rather than fake multi-class labels. |
| **Glass Shatter / Cracked Windshield** | **Yes (Trainable via CarDD)** | CarDD labels `glass shatter`. Combining with component `windshield` yields high-precision identification. |
| **Broken Headlight / Tail Light** | **Yes (Trainable via CarDD)** | CarDD labels `lamp broken`. Spatial intersection with component labels differentiates front vs rear. |
| **Flat Tyre** | **Yes (Trainable via CarDD)** | CarDD provides explicit `flat tire` bounding boxes and polygons. |
| **Bumper / Panel Damage** | **Yes (Spatial Overlap)** | Computed by intersecting damage mask with identified vehicle component. |
| **Structural / Major Crumple** | **No (Fallback to Inspection)** | Unsafe to predict repair costs autonomously; flagged as "Requires Professional Inspection". |

---

## 3. Dataset Validation & Leakage Prevention Rules
* Annotation coordinates must be bounded in $[0.0, 1.0]$.
* Train, validation, and test splits are strictly separated by unique source images (no overlapping hash or base filename).
* Any corrupt image or zero-byte label file is isolated and flagged.
