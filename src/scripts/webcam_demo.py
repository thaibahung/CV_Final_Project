import cv2
import torch
import numpy as np
import argparse
from PIL import Image
from torchvision import transforms
from facenet_pytorch import MTCNN
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.baseline import MultiTaskCNN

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

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = MultiTaskCNN().to(device)
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from {args.model_path}")
    else:
        print(f"Model path {args.model_path} not found. Please train a model first.")
        return

    model.eval()

    # Face Detector
    mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)

    # Transforms (Must match training: Resize -> ToTensor)
    # Note: No random augmentation for inference
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # Video Capture
    cap = cv2.VideoCapture(0 if args.source == 'webcam' else args.source)
    
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    print("Starting inference loop. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV) to RGB (MTCNN/PIL)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        # Detect
        try:
            boxes, probs, points = mtcnn.detect(img_pil, landmarks=True)
        except Exception as e:
            boxes = None

        if boxes is not None:
            # Process largest face
            box = boxes[0]
            landmarks = points[0]
            
            # Align
            aligned_img = align_face(img_rgb, landmarks)
            
            # Crop (using aligned coordinates would be best, but for demo speed,
            # we can often get away with detecting on aligned or just cropping based on rotated logic.
            # However, `align_face` rotates the whole image. The original box `box` is no longer valid exactly.
            # We should re-detect on aligned image for precision, or do a rough crop.
            # Re-detecting might be slow.
            # Strategy: Crop a slightly larger area from original, then align that crop? 
            # Or: Align whole image -> Re-detect (safest but slower).
            # Let's try Re-detect on aligned image.
            
            img_pil_aligned = Image.fromarray(aligned_img)
            boxes_aligned, _ = mtcnn.detect(img_pil_aligned, landmarks=False)
            
            if boxes_aligned is not None:
                box_aligned = boxes_aligned[0]
                x1, y1, x2, y2 = [int(b) for b in box_aligned]
                
                # Expand box slightly
                h, w = aligned_img.shape[:2]
                margin = int(0.1 * max(x2-x1, y2-y1))
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)
                
                face_crop = aligned_img[y1:y2, x1:x2]
                face_pil = Image.fromarray(face_crop)
                
                # Inference
                input_tensor = transform(face_pil).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    age_logits, gender_prob = model(input_tensor)
                    
                    # Age Prediction (Class index)
                    _, age_pred = torch.max(age_logits, 1)
                    age_val = age_pred.item()
                    
                    # Gender Prediction (0=Male, 1=Female usually, check dataset encoding)
                    # In UTKFace: 0=Male, 1=Female
                    gender_val = "Female" if gender_prob.item() > 0.5 else "Male"
                    
                # Visualize on ORIGINAL frame (using original box for location)
                # Note: We aligned the image for inference, but we draw on the raw frame.
                # The original box is roughly correct for location.
                
                bx1, by1, bx2, by2 = [int(b) for b in box]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                
                label = f"Age: {age_val}, Sex: {gender_val}"
                cv2.putText(frame, label, (bx1, by1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('UTKFace Demo', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='webcam', help='Video source: "webcam" or file path')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained .pth model')
    args = parser.parse_args()
    
    main(args)
