# Identity & Behavioral Energy Audit System (CCTV Analytics)

**Developer:** Kanthala Shashi Preetham Reddy 
**Identifier:** B23137  

---

## ⚙️ Methodology & Technical Implementation

This implementation utilizes a multi-stage computer vision pipeline to analyze individual identity and engagement levels from high-angle CCTV feeds.

### 1. Image Enhancement (Preprocessing)
To account for inconsistent lighting and low contrast typical in classroom environments, the system utilizes **CLAHE (Contrast Limited Adaptive Histogram Equalization)**. By converting the frame to the **Lab color space** and applying CLAHE specifically to the **Luminance (L) channel**, we normalize contrast and recover facial details without introducing significant color distortion or digital noise.

### 2. Identity Recognition Engine
* **Detection:** The system employs the **HOG (Histogram of Oriented Gradients)** algorithm. To accurately detect small or distant faces common in wide-angle CCTV, a `number_of_times_to_upsample=3` parameter is applied, effectively increasing the scanning resolution for feature extraction.
* **Encoding:** A **Deep Residual Network (ResNet-34)** generates a unique 128-dimensional vector (embedding) for each detected face.
* **Verification:** Identity is confirmed by calculating the **Euclidean distance** between live encodings and the known database. A match is determined if the distance falls within the defined tolerance threshold.

### 3. Energy Scoring Heuristics
The "Energy Score" is a composite metric derived from three distinct behavioral indicators, providing a proxy for person engagement:
* **Luminance Stability (35%):** Calculates the mean grayscale pixel value of the facial crop to monitor orientation relative to the primary light source.
* **Ocular Analysis (30%):** Utilizes **MediaPipe Face Mesh** to extract 468 3D landmarks and calculate the **Eye Aspect Ratio (EAR)**:
  $$EAR = \frac{||p2 - p6|| + ||p3 - p5||}{2 ||p1 - p4||}$$
* **Temporal Dynamics (35%):** Implements **Farneback Dense Optical Flow** to quantify pixel-level displacement within the bounding box between sampled keyframes, distinguishing between static presence and active participation.



### 4. Spatial Aggregation Logic
To maintain continuity for individuals not present in the reference database (labeled as **UNKNOWN**), the system implements a **Spatial Grid Grouping**. This prevents ID fragmentation by associating "Unknown" detections based on their relative grid coordinates across the temporal sequence, ensuring that a single unknown individual is tracked as a consistent entity (e.g., `UNKNOWN_01`).

---

## ⚠️ Configuration & Cautions

### 1. Data Path Sensitivity
The script is configured to use **Relative Paths** to ensure portability across different environments. 
* **Profiles Directory:** `Dataset_Assignment/Profiles_1`
* **Video Source:** `demo.mp4`
**Note:** Changing the folder structure or renaming directories without updating the `Path` variables in the source code will result in a `FileNotFoundError`.

### 2. Critical Thresholds
* **Match Tolerance:** Set at `0.5`. Decreasing this value (e.g., to `0.40`) increases strictness but may lead to false negatives under motion blur or low light.
* **Keyframe Frequency:** Set at `50`. This value provides a representative sample of the 2-minute duration while maintaining optimized processing speeds.

### 3. Environment Requirements
Ensure all dependencies listed in `requirements.txt` are installed. The system requires **CMake** to be present on the host machine to compile the `dlib` dependency used by the face recognition library.

---

## 🔗 Original Data Source
The dataset used for this implementation can be accessed here:  
[https://drive.google.com/drive/folders/1oBBQOLeeVySabKUQt8eGRsu7AkYTofkQ]
