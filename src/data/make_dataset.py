import pandas as pd
import numpy as np
import cv2
import torch
import os
from facenet_pytorch import MTCNN
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import math

def parse_filename(filename):
    """
    Parse UTKFace filename: [age]_[gender]_[race]_[date].jpg
    """
    try:
        parts = filename.split('_')
        if len(parts) >= 2:
            age = int(parts[0])
            gender = int(parts[1])
            return {'age': age, 'gender': gender, 'file': filename}
    except Exception as e:
        return None
    return None

def align_face(img_rgb, landmarks):
    """
    Align face based on eye coordinates.
    landmarks: shape (5, 2) - left eye, right eye, nose, left mouth, right mouth
    """
    left_eye = landmarks[0]
    right_eye = landmarks[1]
    
    # Calculate angle
    dY = right_eye[1] - left_eye[1]
    dX = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dY, dX))
    
    # Get center for rotation
    eye_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)
    
    # Rotation matrix
    M = cv2.getRotationMatrix2D(eye_center, angle, scale=1.0)
    
    # Warp
    (h, w) = img_rgb.shape[:2]
    aligned = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_CUBIC)
    
    return aligned

def preprocess_data(raw_dir, processed_dir, limit=None):
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize MTCNN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # keep_all=False (get largest), select_largest=True
    mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)
    
    new_data = []
    success_count = 0
    fail_count = 0
    
    files = list(raw_path.glob('*.jpg'))
    print(f"Found {len(files)} images in {raw_dir}")
    
    if limit:
        files = files[:limit]
    
    for file_path in tqdm(files):
        filename = file_path.name
        meta = parse_filename(filename)
        if meta is None:
            continue
            
        img_bgr = cv2.imread(str(file_path))
        if img_bgr is None:
            continue
            
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Detect boxes and landmarks
        try:
            boxes, probs, points = mtcnn.detect(img_pil, landmarks=True)
        except Exception as e:
            # Handle potential rare errors in mtcnn
            print(f"Error detecting {filename}: {e}")
            fail_count += 1
            continue
        
        if boxes is not None:
            # Process best face
            box = boxes[0]
            landmarks = points[0]
            
            # 1. Align
            aligned_img = align_face(img_rgb, landmarks)
            
            # 2. Re-detect on aligned image OR transform box? 
            # Simpler: Just crop using the original box coordinates (rotated)? 
            # NO, if we rotate the image, the box is invalid.
            # Strategy: Crop first with margin, then align? Or Align the whole image then crop?
            # Paper says: "Face Detection... crops out... Facial Landmark Detection... Align"
            # So: Detect -> Crop -> Detect Landmarks on Crop -> Align? 
            # Or Detect -> Landmarks -> Align -> Crop?
            # "After identifying the face, landmark identification and face alignment... performed utilizing same Facenet."
            # "In the procedure of face alignment, facial keypoints have been utilised...". 
            
            # Let's stick to standard practice: Align whole image based on landmarks, then crop.
            # But we need new box coordinates after rotation. 
            # OR we can just use the aligned face. MTCNN 'extract_face' does align+crop but it is black box.
            # Let's do manual alignment as requested.
            
            # Re-implementation of alignment + crop:
            # We already have `aligned_img` (whole image rotated).
            # We need to crop the face from it.
            # To do this robustly without re-detection:
            # Transform the bounding box center to the new coordinate system?
            # Or just re-run detection on the aligned image to get a perfect box? Re-running is safer.
            
            img_pil_aligned = Image.fromarray(aligned_img)
            boxes_aligned, _ = mtcnn.detect(img_pil_aligned, landmarks=False)
            
            if boxes_aligned is not None:
                box = boxes_aligned[0]
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # Add margin? Not explicitly requested but good for "four-sided demarking box"
                w_box = x2 - x1
                h_box = y2 - y1
                margin = int(0.1 * max(w_box, h_box)) # 10% margin
                
                img_h, img_w = aligned_img.shape[:2]
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(img_w, x2 + margin)
                y2 = min(img_h, y2 + margin)
                
                face_crop = aligned_img[y1:y2, x1:x2]
                
                # Resize to standard? 200x200 usually for UTKFace, or 224x224 for ResNet
                face_crop = cv2.resize(face_crop, (200, 200))
                
                # Save
                save_path = proc_path / filename
                cv2.imwrite(str(save_path), cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR))
                
                meta['file_path'] = filename
                new_data.append(meta)
                success_count += 1
            else:
                # Detection failed on aligned image? That can happen if rotation moves it out or artifact.
                # Fallback: Just crop the original face? Or skip?
                # User says all have faces. Let's skip to be safe on quality.
                fail_count += 1
        else:
            # No face detected
            fail_count += 1

    print(f"Processed {success_count} images. Skipped {fail_count} images.")
    
    # Save CSV
    if new_data:
        df = pd.DataFrame(new_data)
        # Create splits
        # Simple random split 80/20? Or per age?
        from sklearn.model_selection import train_test_split
        train_idx, test_idx = train_test_split(list(range(len(df))), test_size=0.2, random_state=42)
        df['split'] = 'train'
        df.loc[test_idx, 'split'] = 'test'
        
        # Add 'age_midpoint' for compatibility with existing dataset class logic if we keeping regression
        df['age_midpoint'] = df['age'] 
        
        df.to_csv(proc_path / 'dataset.csv', index=False)
        print(f"Saved dataset.csv to {proc_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str, required=True)
    parser.add_argument('--processed_dir', type=str, required=True)
    parser.add_argument('--limit', type=int, default=None, help='Limit number of images for testing')
    args = parser.parse_args()
    
    preprocess_data(args.raw_dir, args.processed_dir, args.limit)
