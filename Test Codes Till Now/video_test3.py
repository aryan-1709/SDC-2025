import time
from pathlib import Path
import cv2
import torch
from tqdm import tqdm # Import tqdm

from utils.utils import (
    time_synchronized, select_device, scale_coords,
    xyxy2xywh, non_max_suppression, split_for_trace_model,
    driving_area_mask, lane_line_mask, plot_one_box,
    show_seg_result, AverageMeter, LoadImages
)

def detect_video(video_path, weights='data/weights/yolopv2.pt', img_size=640, conf_thres=0.3, iou_thres=0.45):
    # --- Load model on CPU ---
    device = select_device('cpu')
    model = torch.jit.load(weights, map_location=device)
    model.to(device)
    model.eval()
    half = False  # force full precision (CPU)

    # --- Load video frames ---
    dataset = LoadImages(video_path, img_size=img_size, stride=32)
    
    # --- Fix for Progress Bar ---
    # Attempt to get the total frame count from the video source
    if hasattr(dataset, 'cap') and dataset.cap is not None:
        # If LoadImages uses cv2.VideoCapture and stores it as 'cap'
        total_frames = int(dataset.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    elif hasattr(dataset, 'nf'):
        # If LoadImages calculates the frame count and stores it as 'nf'
        total_frames = dataset.nf
    else:
        # Fallback to len() which is what was failing before, or use a placeholder
        total_frames = len(dataset)
    # Ensure total_frames is at least 1 to avoid division by zero in tqdm
    total_frames = max(1, total_frames) 

    inf_time = AverageMeter()
    nms_time = AverageMeter()
    waste_time = AverageMeter()

    print(f"\n[INFO] Processing video: {video_path}")
    t0 = time.time()
    
    # Use the corrected total_frames for tqdm
    for path, img, im0s, vid_cap in tqdm(dataset, desc="Processing Frames", total=total_frames):
        img = torch.from_numpy(img).to(device)
        img = img.float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # --- Inference ---
        t1 = time_synchronized()
        [pred, anchor_grid], seg, ll = model(img)
        t2 = time_synchronized()

        tw1 = time_synchronized()
        pred = split_for_trace_model(pred, anchor_grid)
        tw2 = time_synchronized()

        # --- Non-Max Suppression ---
        t3 = time_synchronized()
        pred = non_max_suppression(pred, conf_thres, iou_thres)
        t4 = time_synchronized()

        # --- Masks ---
        da_seg_mask = driving_area_mask(seg)
        ll_seg_mask = lane_line_mask(ll)

        # --- Draw detections ---
        for det in pred:
            im0 = im0s.copy()
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    plot_one_box(xyxy, im0, line_thickness=2)
            # Overlay segmentation results
            show_seg_result(im0, (da_seg_mask, ll_seg_mask), is_demo=True)

            # --- Show output window ---
            cv2.imshow("YOLOPv2 Detection", im0)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        inf_time.update(t2 - t1, img.size(0))
        nms_time.update(t4 - t3, img.size(0))
        waste_time.update(tw2 - tw1, img.size(0))

    print("\n[INFO] Inference finished.")
    print(f"Inference time: {inf_time.avg:.4f}s/frame, NMS time: {nms_time.avg:.4f}s/frame")
    print(f"Total time: {time.time() - t0:.3f}s")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    video_path = "data/road_video2.mp4"  # path to your input .mp4 video
    
    
    
    weights = "data/weights/yolopv2.pt"
    detect_video(video_path, weights)
