import cv2
import torch
import numpy as np
import sys
from pathlib import Path

# Add AlphaPose to path
sys.path.insert(0, str(Path(__file__).parent))

# AlphaPose imports
from alphapose.utils.config import update_config
from alphapose.models import builder
from alphapose.utils.presets import SimpleTransform
from alphapose.datasets import Mscoco

# Ultralytics YOLO
from ultralytics import YOLO

class YOLOAlphaPoseViewer:
    def __init__(self, cfg_file, checkpoint_path):
        """
        Initialize YOLO for detection + AlphaPose for pose
        """
        print("=" * 60)
        print("YOLOv8 + AlphaPose Real-time Viewer")
        print("=" * 60)
        
        # Load YOLO
        print("\n1. Loading YOLOv8...")
        self.yolo = YOLO('yolov8n.pt')
        print("   ✅ YOLOv8 loaded!")
        
        # Load AlphaPose config
        print("\n2. Loading AlphaPose...")
        self.cfg = update_config(cfg_file)
        
        # Load pose model
        self.model = builder.build_sppe(self.cfg.MODEL, self.cfg.DATA_PRESET)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
        self.model.eval()
        
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print("   ✅ Using GPU")
        else:
            print("   ✅ Using CPU")
        
        # Get input size
        self.input_size = self.cfg.DATA_PRESET.IMAGE_SIZE
        self.output_size = self.cfg.DATA_PRESET.HEATMAP_SIZE
        
        # Create dataset for transform
        try:
            self.dataset = Mscoco(False, **self.cfg.DATASET)
        except:
            self.dataset = self._create_simple_dataset()
        
        # Setup transform
        self.transform = SimpleTransform(
            dataset=self.dataset,
            scale_factor=0,
            add_dpg=False,
            input_size=self.input_size,
            output_size=self.output_size,
            rot=0,
            sigma=1.0,
            train=False
        )
        
        print("   ✅ AlphaPose loaded!")
        print("=" * 60 + "\n")
    
    def _create_simple_dataset(self):
        """Create a simple dataset with required attributes"""
        class SimpleDataset:
            def __init__(self):
                self.joint_pairs = [
                    [0, 1], [0, 2], [1, 3], [2, 4],
                    [5, 6], [5, 7], [6, 8], [7, 9],
                    [5, 11], [6, 12], [11, 12],
                    [11, 13], [12, 14], [13, 15], [14, 16]
                ]
                self.num_joints = 17
                self.scale_factor = 0
                self.rot_factor = 0
                self.sigma = 1.0
                self.input_size = [256, 192]
                self.output_size = [64, 48]
                self.flip = False
                self.flip_pairs = []
                self.face_hand_net = None
                self.face_hand_net_type = None
        return SimpleDataset()
    
    def get_pose(self, person_crop):
        """Get pose for a single person crop"""
        try:
            # Prepare crop
            h, w = person_crop.shape[:2]
            result = self.transform.test_transform(person_crop, [0, 0, w, h])
            img = result[0].unsqueeze(0)
            
            if torch.cuda.is_available():
                img = img.cuda()
            
            # Run inference
            with torch.no_grad():
                output = self.model(img)
            
            # Extract keypoints
            keypoints = self._extract_keypoints(output)
            return keypoints
            
        except Exception as e:
            return None
    
    def _extract_keypoints(self, output):
        """Extract keypoints from model output"""
        try:
            if isinstance(output, (list, tuple)):
                output = output[-1]
            
            pred = output.detach().cpu().numpy()
            
            if len(pred.shape) == 4:
                num_joints = pred.shape[1]
                keypoints = np.zeros((num_joints, 3))
                output_h, output_w = pred.shape[2], pred.shape[3]
                
                for j in range(num_joints):
                    hm = pred[0, j]
                    if hm.max() > 0.15:
                        max_idx = np.argmax(hm)
                        y = max_idx // output_w
                        x = max_idx % output_w
                        scale_x = self.input_size[0] / output_w
                        scale_y = self.input_size[1] / output_h
                        keypoints[j] = [x * scale_x, y * scale_y, hm.max()]
                
                return keypoints
            return None
        except:
            return None
    
    def draw_skeleton(self, frame, keypoints, offset_x, offset_y, crop_w, crop_h):
        """Draw skeleton on frame with offset"""
        if keypoints is None:
            return frame
        
        connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (5, 6), (5, 7), (6, 8), (7, 9),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (12, 14), (13, 15), (14, 16)
        ]
        
        input_w, input_h = self.input_size
        scale_x = crop_w / input_w
        scale_y = crop_h / input_h
        
        # Draw keypoints
        for i, kp in enumerate(keypoints):
            if kp[2] > 0.05:
                x = int(kp[0] * scale_x + offset_x)
                y = int(kp[1] * scale_y + offset_y)
                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
                cv2.putText(frame, str(i), (x+5, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # Draw connections
        for kp1_idx, kp2_idx in connections:
            if kp1_idx < len(keypoints) and kp2_idx < len(keypoints):
                if keypoints[kp1_idx][2] > 0.05 and keypoints[kp2_idx][2] > 0.05:
                    x1 = int(keypoints[kp1_idx][0] * scale_x + offset_x)
                    y1 = int(keypoints[kp1_idx][1] * scale_y + offset_y)
                    x2 = int(keypoints[kp2_idx][0] * scale_x + offset_x)
                    y2 = int(keypoints[kp2_idx][1] * scale_y + offset_y)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        
        return frame
    
    def process_frame(self, frame):
        """Process frame: YOLO detects people, AlphaPose gets skeleton"""
        # Step 1: YOLO detects people
        results = self.yolo(frame, classes=[0], conf=0.5, verbose=False)
        
        # Draw YOLO boxes and get crops
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            
            # Ensure box is within frame
            h, w = frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{confidence:.2f}", (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Step 2: Crop person
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue
            
            # Step 3: Get pose
            keypoints = self.get_pose(person_crop)
            
            # Step 4: Draw skeleton
            if keypoints is not None:
                frame = self.draw_skeleton(frame, keypoints, x1, y1, x2-x1, y2-y1)
        
        return frame
    
    def run_video(self, video_path, display_width=640, display_height=360):
        """Run on video"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"📹 Video: {fps} FPS, {total_frames} frames")
        print("Press 'q' to quit\n")
        
        frame_delay = max(1, 1000 // fps)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            processed = self.process_frame(frame)
            
            # Add info
            cv2.putText(processed, f"Frame: {frame_count}/{total_frames}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Resize for display
            processed = cv2.resize(processed, (display_width, display_height))
            
            # Show
            cv2.imshow('YOLOv8 + AlphaPose', processed)
            
            if cv2.waitKey(frame_delay) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Done! Processed {frame_count} frames")

def main():
    CONFIG_FILE = "configs/coco/resnet/256x192_res50_lr1e-3_1x.yaml"
    CHECKPOINT = "pretrained_models/fast_res50_256x192.pth"
    VIDEO_PATH = "D:/pedestrain/gp_set_0001/gp_set_0001_vid_0003.MP4"
    
    viewer = YOLOAlphaPoseViewer(CONFIG_FILE, CHECKPOINT)
    viewer.run_video(VIDEO_PATH)

if __name__ == "__main__":
    main()