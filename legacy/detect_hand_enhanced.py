import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 64
hand_model = None

def get_model():
    """Load model only when needed"""
    global hand_model
    if hand_model is None:
        try:
            hand_model = load_model("hand_detector_enhanced.h5")
        except:
            hand_model = load_model("hand_detector.h5")
    return hand_model

def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """Remove overlapping detections"""
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        union = areas[i] + areas[order[1:]] - intersection
        iou = intersection / union
        
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    
    return keep

def detect_hand_multi_scale(img, step=30, box_sizes=[96, 128, 160], threshold=0.6):
    """Multi-scale detection with NMS"""
    h, w, _ = img.shape
    all_boxes, all_scores = [], []
    model = get_model()
    
    for box_size in box_sizes:
        for y in range(0, h - box_size, step):
            for x in range(0, w - box_size, step):
                crop = img[y:y + box_size, x:x + box_size]
                if crop.size == 0:
                    continue
                
                crop_resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE)) / 255.0
                pred = model.predict(np.expand_dims(crop_resized, axis=0), verbose=0)[0][0]
                
                if pred > threshold:
                    all_boxes.append([x, y, x + box_size, y + box_size])
                    all_scores.append(float(pred))
    
    if len(all_boxes) == 0:
        return None
    
    keep_indices = non_max_suppression(all_boxes, all_scores, iou_threshold=0.3)
    if len(keep_indices) == 0:
        return None
    
    best_idx = keep_indices[0]
    return tuple(all_boxes[best_idx]), all_scores[best_idx]

def detect_hand(img, step=30, box_size=128, threshold=0.6):
    """Detect hand in image - tries single scale first, then multi-scale"""
    h, w, _ = img.shape
    best_box, best_score = None, 0
    model = get_model()
    
    # Try single scale first (faster)
    for y in range(0, h - box_size, step):
        for x in range(0, w - box_size, step):
            crop = img[y:y + box_size, x:x + box_size]
            if crop.size == 0:
                continue
            
            crop_resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE)) / 255.0
            pred = model.predict(np.expand_dims(crop_resized, axis=0), verbose=0)[0][0]
            
            if pred > threshold and pred > best_score:
                best_score = pred
                best_box = (x, y, x + box_size, y + box_size)
    
    # Fallback to multi-scale if needed
    if best_box is None:
        result = detect_hand_multi_scale(img, step=step, threshold=threshold*0.9)
        if result is not None:
            best_box, _ = result
    
    return best_box


# Run as standalone test
if __name__ == "__main__":
    img = cv2.imread("test.jpg")
    if img is None:
        print("❌ test.jpg not found — check path!")
    else:
        box = detect_hand(img)
        if box is None:
            print("🚫 No hand detected")
        else:
            x1, y1, x2, y2 = box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, "Hand Detected", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Enhanced Hand Detection", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()




