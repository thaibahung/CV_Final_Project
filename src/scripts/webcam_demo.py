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
from src.models.pretrained import MultiTaskResNet50, MultiTaskVGG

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
    if args.val_model.lower() == 'custom':
        model = MultiTaskCNN().to(device)
    elif args.val_model.lower() == 'resnet50':
        model = MultiTaskResNet50(pretrained=False).to(device) # Pretrained=False because we load weights
    elif args.val_model.lower() == 'vgg16':
        model = MultiTaskVGG(version='vgg16', pretrained=False).to(device)
    elif args.val_model.lower() == 'vgg19':
        model = MultiTaskVGG(version='vgg19', pretrained=False).to(device)
    else:
        raise ValueError(f"Unsupported model: {args.val_model}")

    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded {args.val_model} model from {args.model_path}")
    else:
        print(f"Model path {args.model_path} not found. Please train a model first.")
        return

    model.eval()

    # Face Detector
    mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)

    # Transforms (Must match training: Resize -> ToTensor)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
            
            # Crop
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
                    age_pred = model(input_tensor)
                    age_val = int(age_pred.item())
                    
                # Visualize on ORIGINAL frame
                bx1, by1, bx2, by2 = [int(b) for b in box]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                
                label = f"Age: {age_val}"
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
    parser.add_argument('--val_model', type=str, default='custom', choices=['custom', 'resnet50', 'vgg16', 'vgg19'], help='Model architecture to load')
    args = parser.parse_args()
    
    main(args)
