import pandas as pd
import numpy as np
import cv2
import torch
import os
from facenet_pytorch import MTCNN
from pathlib import Path
from tqdm import tqdm
from PIL import Image

def get_age_midpoint(age_range):
    try:
        start, end = map(int, age_range.split('-'))
        return (start + end) / 2.0
    except:
        return np.nan

def preprocess_data(raw_dir, processed_dir, csv_name='age_detection.csv'):
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    
    csv_path = raw_path / csv_name
    if not csv_path.exists():
        print("CSV not found.")
        return

    df = pd.read_csv(csv_path)
    # Fix column name if needed
    file_col = 'file' if 'file' in df.columns else 'file_path'
    
    # Initialize MTCNN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)
    
    new_data = []
    
    # Create subdirectories in processed folder
    for age_group in df['age'].unique():
        (proc_path / 'train' / age_group).mkdir(parents=True, exist_ok=True)
        (proc_path / 'test' / age_group).mkdir(parents=True, exist_ok=True)

    success_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        rel_path = row[file_col]
        full_path = raw_path / rel_path
        
        if not full_path.exists():
            continue
            
        # MTCNN expects PIL images or numpy arrays (RGB)
        img_bgr = cv2.imread(str(full_path))
        if img_bgr is None:
            continue
            
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Detect and crop
        # MTCNN.forward returns faces, or we can use detector directly
        # detect returns boxes, probs
        boxes, _ = mtcnn.detect(img_pil)
        
        if boxes is not None:
            box = boxes[0] # Select largest is True, so first one is what we want
            x1, y1, x2, y2 = [int(b) for b in box]
            
            # Add margin
            w = x2 - x1
            h = y2 - y1
            margin = int(0.1 * max(w, h))
            img_h, img_w = img_rgb.shape[:2]
            
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(img_w, x2 + margin)
            y2 = min(img_h, y2 + margin)
            
            face_img = img_rgb[y1:y2, x1:x2]
        else:
            # Fallback: center crop
            print(f"\nNo face detected in {rel_path}, taking center crop.")
            h, w = img_rgb.shape[:2]
            min_dim = min(h, w)
            start_x = (w - min_dim) // 2
            start_y = (h - min_dim) // 2
            face_img = img_rgb[start_y:start_y+min_dim, start_x:start_x+min_dim]
            
        # Resize using cv2
        face_img = cv2.resize(face_img, (224, 224))
        
        # Save (convert back to BGR for cv2.imwrite)
        save_path = proc_path / rel_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        cv2.imwrite(str(save_path), cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
        
        # Record new metadata
        new_row = row.copy()
        new_row['age_midpoint'] = get_age_midpoint(row['age'])
        new_data.append(new_row)
        success_count += 1

    new_df = pd.DataFrame(new_data)
    new_df.to_csv(proc_path / 'dataset.csv', index=False)
    print(f"Processed {success_count} images. Saved metadata to {proc_path / 'dataset.csv'}")

if __name__ == "__main__":
    preprocess_data(
        r'c:\Users\Lenovo\Desktop\CV_Final_Project\data\Raw',
        r'c:\Users\Lenovo\Desktop\CV_Final_Project\data\Processed'
    )
