import time
import cv2
import torch
import numpy as np
from utils.utils import (
    select_device, time_synchronized,
    split_for_trace_model, lane_line_mask,
    driving_area_mask, show_seg_result,
    non_max_suppression, scale_coords,
    plot_one_box, letterbox
)


def detect_yolopv2_camera(weights='data/weights/yolopv2.pt', img_size=640, camera_id=0, conf_thres=0.3, iou_thres=0.45):
    # --- Setup model ---
    device = select_device('')  # automatically selects CUDA if available
    model = torch.jit.load(weights, map_location=device)
    model.to(device).eval()

    half = device.type != 'cpu'  # use FP16 if on GPU

    if half:
        model.half()

    # --- Initialize camera ---
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    print(f"\n[INFO] Starting live camera feed on device: {device}\nPress 'q' to quit.\n")

    frame_id=0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Camera feed ended or cannot read frame.")
            break
        frame_id+=1
        im0 = cv2.resize(frame, (1280, 720))
        img = letterbox(im0, img_size, stride=32)[0]

        # BGR → RGB and HWC → CHW
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()  # FP16 for GPU, FP32 for CPU
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # --- Inference ---
        with torch.no_grad():
            t1 = time_synchronized()
            [pred, anchor_grid], seg, ll = model(img)
            t2 = time_synchronized()

        # seg=seg.to('cpu')
        # ll=ll.to('cpu')
        # pred=[p.to('cpu') for p in pred]

        # --- Object detection processing ---
        pred = split_for_trace_model(pred, anchor_grid)
        det = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)[0]

        # --- Segmentation masks ---
        da_seg_mask = driving_area_mask(seg)
        ll_seg_mask = lane_line_mask(ll)

        # --- Combine masks on original image ---
        show_seg_result(im0, (da_seg_mask, ll_seg_mask), is_demo=True)

        # --- Draw bounding boxes for detections ---
        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
            for *xyxy, conf, cls in det:
                label = f'{int(cls)} {conf:.2f}'
                plot_one_box(xyxy, im0, label=label, line_thickness=2)

        # --- Display ---
        fps = 1 / (t2 - t1)
        cv2.putText(im0, f'FPS: {fps:.1f}', (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        cv2.imshow("YOLOPv2 - Camera (CUDA)", im0)

        if torch.cuda.is_available() and (frame_id%30 == 0):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    weights = "data/weights/yolopv2.pt"
    detect_yolopv2_camera(weights)