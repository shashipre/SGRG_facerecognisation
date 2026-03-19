import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from datetime import date
import face_recognition
import mediapipe as mp
from PIL import Image

KNOWN_FACES_DIR  = Path(r"c:\Users\shash\OneDrive\Documents\Desktop\SGRC\SGRG_facerecognisation\Dataset_Assignment\Profiles_1")
VIDEO_PATH       = Path(r"c:\Users\shash\OneDrive\Documents\Desktop\SGRC\SGRG_facerecognisation\Dataset_Assignment\Video_1\Class_8_cctv_video_1.mov")
REPORT_HTML_OUT  = Path("report.html")
INTEGRATION_OUT  = Path("integration_output.json")

SCHOOL_NAME      = "Arvintree School"   # change this
MATCH_THRESHOLD  = 0.5           # 0.55 works well for CCTV quality; lower = stricter
MAX_KEYFRAMES    = 50            # how many frames to sample from the video

def load_known_faces(folder: Path) -> dict:
    known = {}
    for file in folder.glob("*.*"):
        name = file.stem
        image = face_recognition.load_image_file(file)
        encodings = face_recognition.face_encodings(image, num_jitters=10)
        if len(encodings) > 0:
            if name not in known:
                known[name] = []
            known[name].append(encodings[0])
        else:
            print(f"Warning: No face found in {file}")
    return known
def extract_keyframes(video_path: Path, max_frames: int) -> list:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        return []

    # Calculate step size to sample evenly across the video [cite: 7]
    step = max(1, total_frames // max_frames)
    frames = []
    
    # Initialize CLAHE for lighting enhancement [cite: 7]
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))

    for i in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret or len(frames) >= max_frames:
            break
            
        # Apply CLAHE to the L-channel for better CCTV visibility [cite: 7]
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
        l, a, b = cv2.split(lab)
        l = clahe.apply(l)
        enhanced_frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_Lab2BGR)
        
        frames.append((i, enhanced_frame))
        
    cap.release()
    return frames
def detect_and_match(frame: np.ndarray, known: dict, threshold: float) -> list:
    # Convert BGR to RGB for face_recognition
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Challenge: Handle 20px faces by upsampling 
    # 'cnn' is more accurate but slower; 'hog' is faster for real-time.
    face_locations = face_recognition.face_locations(rgb_frame, number_of_times_to_upsample=3, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    detections = []
    
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        name = "UNKNOWN"
        confidence = 0.0
        matched = False
        
        # Compare against every person in our known database
        for known_name, known_encoding_list in known.items():
            # face_recognition.compare_faces returns a list of Booleans
            matches = face_recognition.compare_faces(known_encoding_list, face_encoding, tolerance=threshold)
            
            if True in matches:
                name = known_name
                matched = True
                # Calculate distance (lower is better, so we flip it for confidence)
                face_distances = face_recognition.face_distance(known_encoding_list, face_encoding)
                confidence = 1.0 - min(face_distances)
                break
        
        # Create the face crop and bbox for the next steps
        face_crop = frame[top:bottom, left:right]
        bbox = (left, top, right - left, bottom - top) # (x, y, w, h)

        detections.append({
            "name": name,
            "matched": matched,
            "confidence": float(confidence),
            "bbox": bbox,
            "face_crop": face_crop
        })
        
    return detections

def compute_face_brightness(face_crop: np.ndarray) -> float:
    # TODO: Grayscale mean pixel value scaled to 0–100 
    if face_crop.size == 0: return 50.0
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray) / 2.55)

# Initialize MediaPipe once outside the function for performance
mp_face_mesh = mp.solutions.face_mesh
mesh_worker = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

def compute_eye_openness(face_crop: np.ndarray) -> float:
    if face_crop.size == 0: return 50.0
    
    rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    results = mesh_worker.process(rgb_crop)
    
    if not results.multi_face_landmarks:
        return 50.0 # Neutral fallback 

    # Indices for EAR calculation (Eye Aspect Ratio)
    # Left Eye: 159 (top), 145 (bottom), 33 (left), 133 (right)
    # Right Eye: 386 (top), 374 (bottom), 362 (left), 263 (right)
    landmarks = results.multi_face_landmarks[0].landmark
    
    def get_dist(p1_idx, p2_idx):
        p1 = landmarks[p1_idx]
        p2 = landmarks[p2_idx]
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    left_ear = get_dist(159, 145) / (get_dist(33, 133) + 1e-6)
    right_ear = get_dist(386, 374) / (get_dist(362, 263) + 1e-6)
    
    avg_ear = (left_ear + right_ear) / 2.0
    # Scale to 0-100 (Normal EAR is ~0.2 - 0.35)
    return float(np.clip(avg_ear * 300, 0, 100))

def compute_movement(prev_frame, curr_frame: np.ndarray, bbox: tuple) -> float:
    """
    Dense optical flow magnitude in the face bounding box region, scaled 0–100.
    """
    if prev_frame is None:
        return 0.0

    # 1. Extract Bounding Box coordinates
    x, y, w, h = bbox
    
    # 2. Safety check: ensure ROI is within frame boundaries
    y1, y2 = max(0, y), min(curr_frame.shape[0], y + h)
    x1, x2 = max(0, x), min(curr_frame.shape[1], x + w)
    
    if (y2 - y1) < 2 or (x2 - x1) < 2:
        return 0.0

    # 3. Get Grayscale ROIs for both frames
    prev_roi = cv2.cvtColor(prev_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    curr_roi = cv2.cvtColor(curr_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    # 4. Calculate Farneback Optical Flow
    # Parameters: pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2
    flow = cv2.calcOpticalFlowFarneback(
        prev_roi, curr_roi, None, 
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    # 5. Compute magnitude of the 2D flow vectors
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # 6. Average the magnitude and scale to 0-100
    # A multiplier of 15-20 is usually good for typical CCTV movement
    avg_movement = np.mean(mag)
    movement_score = float(np.clip(avg_movement * 20, 0, 100))

    return movement_score
def aggregate_persons(all_detections: list, known_face_encodings: dict) -> list:
    known_groups = {}
    unknown_spatial_groups = {}
    grid_size = 250

    for d in all_detections:
        name = d["name"]
        x, y, w, h = d["bbox"]
        seat_id = ((x + w // 2) // grid_size, (y + h // 2) // grid_size)

        if name != "UNKNOWN":
            if name not in known_groups:
                known_groups[name] = {"data": [], "frames": []}
            known_groups[name]["data"].append(d)
            known_groups[name]["frames"].append(d["frame_idx"])
        else:
            if seat_id not in unknown_spatial_groups:
                unknown_spatial_groups[seat_id] = {"data": [], "frames": []}
            unknown_spatial_groups[seat_id]["data"].append(d)
            unknown_spatial_groups[seat_id]["frames"].append(d["frame_idx"])

    summary_list = []
    for name, content in known_groups.items():
        summary_list.append(create_summary_item(name, content, True, len(summary_list)))

    for seat_id, content in unknown_spatial_groups.items():
        summary_list.append(create_summary_item(f"UNKNOWN_{len(summary_list)+1:02d}", content, False, len(summary_list)))

    return summary_list

def encode_b64(img: np.ndarray, size=(240, 240)) -> str:
    """Resize to size, encode as JPEG, return base64 string."""
    if img is None or img.size == 0:
        # Return a black placeholder if no image
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    
    resized = cv2.resize(img, size, interpolation=cv2.INTER_LANCZOS4)
    _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf).decode("utf-8")

def verdict(score: float) -> str:
    """Returns 'high', 'moderate', or 'low' based on score."""
    if score >= 75: return "high"
    if score >= 50: return "moderate"
    return "low"
def create_summary_item(name, content, matched, index):
    data = content["data"]
    
    # 1. Sharpness Filtering (Laplacian Variance)
    scored_crops = []
    MIN_SHARPNESS = 40.0 # Adjust this: higher = stricter (less blur)
    
    for d in data:
        crop = d["face_crop"]
        if crop.size == 0: continue
        score = cv2.Laplacian(crop, cv2.CV_64F).var()
        
        # Only keep it if it's somewhat clear
        if score > MIN_SHARPNESS:
            scored_crops.append((score, crop))
    
    # If EVERY image was blurry, take the best of the bad bunch
    if not scored_crops:
        for d in data:
            crop = d["face_crop"]
            if crop.size == 0: continue
            score = cv2.Laplacian(crop, cv2.CV_64F).var()
            scored_crops.append((score, crop))

    # Sort and take top 3
    scored_crops.sort(key=lambda x: x[0], reverse=True)
    top_crops = [c[1] for c in scored_crops[:3]]
    snapshots_b64 = [encode_b64(img) for img in top_crops]
    
    # 2. Get Reference Image
    original_b64 = ""
    if matched:
        for ext in [".jpg", ".png", ".jpeg"]:
            ref_path = KNOWN_FACES_DIR / f"{name}{ext}"
            if ref_path.exists():
                with open(ref_path, "rb") as img_file:
                    original_b64 = base64.b64encode(img_file.read()).decode('utf-8')
                break

    # 3. Energy Calculations
    avg_b = int(np.mean([d["brightness"] for d in data]))
    avg_e = int(np.mean([d["eye_openness"] for d in data]))
    avg_m = int(np.mean([d["movement"] for d in data]))
    energy_score = int((avg_b * 0.35) + (avg_e * 0.30) + (avg_m * 0.35))

    return {
        "person_id": f"SCHOOL_P{index+1:04d}",
        "name": name,
        "matched": matched,
        "energy_score": min(100, energy_score), # Cap at 100%
        "verdict": verdict(energy_score),
        "original_b64": original_b64,
        "snapshots": snapshots_b64,
        "energy_breakdown": {"face_brightness": avg_b, "eye_openness": avg_e, "movement_activity": avg_m}
    }
def generate_report(persons: list, output_path: Path):
    style = """
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f0f2f5; padding: 20px; }
        .card { background: white; border-radius: 12px; padding: 25px; margin-bottom: 25px; box-shadow: 0 4px 10px rgba(0,0,0,0.08); border-top: 5px solid #4a90e2; }
        .card.unknown { border-top: 5px solid #95a5a6; }
        .comparison-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; }
        .comparison-row { display: flex; gap: 20px; align-items: flex-start; flex-wrap: wrap; }
        .img-box { text-align: center; }
        .img-main { width: 140px; height: 140px; object-fit: cover; border: 3px solid #4a90e2; border-radius: 8px; background: #eee; }
        .img-snap { width: 110px; height: 110px; object-fit: cover; border: 2px solid #bdc3c7; border-radius: 6px; transition: transform 0.2s; }
        .img-snap:hover { transform: scale(1.1); z-index: 10; }
        .placeholder { width: 140px; height: 140px; background: #dfe6e9; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: #7f8c8d; font-size: 12px; font-weight: bold; border: 3px dashed #bdc3c7; }
        .tag { font-size: 10px; font-weight: bold; color: #7f8c8d; margin-top: 6px; display: block; text-transform: uppercase; }
        .energy-badge { background: #ecf0f1; padding: 10px 20px; border-radius: 50px; font-weight: bold; }
        .status-high { color: #27ae60; } .status-moderate { color: #f39c12; } .status-low { color: #e74c3c; }
        .divider { width: 2px; background: #eee; height: 140px; margin: 0 10px; }
    </style>
    """
    
    html = f"<html><head>{style}</head><body><h1 style='text-align:center;'>Classroom Identity & Energy Audit</h1>"

    for p in persons:
        card_class = "" if p['matched'] else "unknown"
        
        if p['matched'] and p['original_b64']:
            ref_html = f"""
            <div class='img-box'>
                <img class='img-main' src='data:image/jpeg;base64,{p['original_b64']}'>
                <span class='tag'>Database Profile</span>
            </div>"""
        else:
            ref_html = f"""
            <div class='img-box'>
                <div class='placeholder'>NO PROFILE<br>FOUND</div>
                <span class='tag'>Unknown Entity</span>
            </div>"""

        snaps_html = ""
        for i, b64 in enumerate(p['snapshots']):
            snaps_html += f"""
            <div class='img-box'>
                <img class='img-snap' src='data:image/jpeg;base64,{b64}'>
                <span class='tag'>Best Snap {i+1}</span>
            </div>"""

        html += f"""
        <div class='card {card_class}'>
            <div class='comparison-header'>
                <h2 style='margin:0;'>{p['name']} <small style='color:#95a5a6;'>({p['person_id']})</small></h2>
                <div class='energy-badge status-{p['verdict']}'>Energy Score: {p['energy_score']}%</div>
            </div>
            
            <div class='comparison-row'>
                {ref_html}
                <div class='divider'></div>
                <div style='display:flex; gap:15px;'>
                    {snaps_html}
                </div>
                <div style='margin-left:auto; text-align:right; color:#7f8c8d; font-size:13px;'>
                    <p>Brightness: {p['energy_breakdown']['face_brightness']}</p>
                    <p>Eye Openness: {p['energy_breakdown']['eye_openness']}</p>
                    <p>Movement: {p['energy_breakdown']['movement_activity']}</p>
                </div>
            </div>
        </div>"""
    
    html += "</body></html>"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

def write_integration_json(persons: list, output_path: Path, 
                           video_name: str, processing_time: float):
    """
    Write integration_output.json following the schema exactly.
    """
    output = {
        "source": "p1_identity_energy",
        "school": SCHOOL_NAME,
        "date": str(date.today()),
        "video_file": video_name,
        "total_persons_matched": sum(1 for p in persons if p["matched"]),
        "total_persons_unknown": sum(1 for p in persons if not p["matched"]),
        "processing_time_sec": processing_time,
        "persons": persons
    }
    
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"✅ Integration JSON saved to {output_path}")

if __name__ == "__main__":
    t0 = time.time()

    print("🚀 Step 1: Loading known faces...")
    known = load_known_faces(KNOWN_FACES_DIR)
    if not known:
        print("❌ Error: No images found in known_faces/. Add photos and try again.")
        exit()

    print(f"🚀 Step 2: Extracting up to {MAX_KEYFRAMES} keyframes...")
    frames = extract_keyframes(VIDEO_PATH, MAX_KEYFRAMES)
    if not frames:
        print(f"❌ Error: Could not read video at {VIDEO_PATH}")
        exit()

    print("🚀 Step 3 & 4: Analyzing frames (Identity + Energy)...")
    all_detections = []
    prev_frame = None
    
    for idx, (frame_idx, current_frame) in enumerate(frames):
        # Find and Match Identity
        detections = detect_and_match(current_frame, known, MATCH_THRESHOLD)
        
        for d in detections:
            # Calculate Energy Components
            d["frame_idx"]    = frame_idx
            d["brightness"]   = compute_face_brightness(d["face_crop"])
            d["eye_openness"] = compute_eye_openness(d["face_crop"])
            # Compute movement by comparing against the previous keyframe
            d["movement"]     = compute_movement(prev_frame, current_frame, d["bbox"])
            
            all_detections.extend([d])
        
        prev_frame = current_frame
        print(f"   Processed frame {idx+1}/{len(frames)}", end="\r")

    print("\n🚀 Step 5: Aggregating results...")
    final_persons = aggregate_persons(all_detections, known)

    processing_time = round(time.time() - t0, 2)

    print("🚀 Step 6 & 7: Generating Deliverables...")
    generate_report(final_persons, REPORT_HTML_OUT)
    write_integration_json(final_persons, INTEGRATION_OUT, str(VIDEO_PATH), processing_time)

    print("-" * 50)
    print(f"✅ FINISHED in {processing_time}s")
    print(f"📊 Persons Found: {len(final_persons)}")
    for p in final_persons:
        print(f"   - {p['name']}: {p['energy_score']}% ({p['verdict']})")
    print("-" * 50)