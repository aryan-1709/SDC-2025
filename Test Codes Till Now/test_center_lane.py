import time
from pathlib import Path
import cv2
import torch
import numpy as np
from tqdm import tqdm  # progress bar
import matplotlib.pyplot as plt

# --- Make sure all your utils are imported ---
# (Assuming utils.utils contains all the required functions)
torch.backends.cudnn.benchmark = True
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

from utils.utils import (
    time_synchronized, select_device, scale_coords,
    xyxy2xywh, non_max_suppression, split_for_trace_model,
    driving_area_mask, lane_line_mask, plot_one_box,
    show_seg_result, AverageMeter, LoadImages, letterbox
)


def detect_video(video_path, weights='data/weights/yolopv2.pt', img_size=640, conf_thres=0.3, iou_thres=0.45):
    # --- Load model on GPU (CUDA) ---
    
    device = select_device('0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    # Load TorchScript model
    model = torch.jit.load(weights, map_location=device)
    model.to(device).eval()

    # Use half precision (FP16) if on CUDA for faster inference
    half = device.type != 'cpu'
    if half:
        model.half()

    # --- Load video frames ---
    dataset = LoadImages(video_path, img_size=img_size, stride=32)

    # --- Estimate total frames for tqdm ---
    if hasattr(dataset, 'cap') and dataset.cap is not None:
        total_frames = int(dataset.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    elif hasattr(dataset, 'nf'):
        total_frames = dataset.nf
    else:
        total_frames = len(dataset)
    total_frames = max(1, total_frames)

    inf_time = AverageMeter()
    nms_time = AverageMeter()
    waste_time = AverageMeter()

    print(f"\n[INFO] Processing video: {video_path}")
    t0 = time.time()
    i = 0

    # --- Initialize Video Writer ---
    # Get frame size (width, height) from the first frame of the video
    '''_, im0s, _, _ = next(iter(dataset))
    h, w, _ = im0s.shape
    output_video = 'output_video.mp4'

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Use 'XVID' codec for .avi files
    fps = 30  # You can change the frame rate as needed
    if hasattr(dataset, 'cap') and dataset.cap is not None:
        original_fps = dataset.cap.get(cv2.CAP_PROP_FPS)
    if original_fps > 0:
        fps = original_fps
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (w, h))  # Output video file

    print(f"[INFO] Saving processed video to: {output_video}")'''
    
    # --- Main Loop ---
    for path, img, im0s, vid_cap in tqdm(dataset, desc="Processing Frames", total=total_frames):
        # Convert numpy image (HWC, BGR, 0-255) → Torch tensor (NCHW, RGB, 0-1)
        h, w, _ = im0s.shape
        # im0s[:h//2, :] = 0  # <-- This line was in your code, uncomment if needed
        img2 = im0s.copy()
        img2[:h//2, :] = 0
        img_size = 640
        img = letterbox(img2, img_size, stride=32)[0]
        
        # BGR → RGB and HWC → CHW
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(device, non_blocking=True)
        
        img = img.half() if half else img.float()  # FP16 if available
        img /= 255.0  # Normalize to [0, 1]
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # --- Inference ---
        t1 = time_synchronized()
        with torch.no_grad():
            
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

        da_seg_mask[:] = 0
        # --- Draw detections ---
        im0 = im0s.copy()
        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    plot_one_box(xyxy, im0, line_thickness=2)

        # Overlay segmentation results
        # da_seg_mask*=0 # <-- This was in your code, uncomment if you want to disable driving area
        # show_seg_result(im0, (da_seg_mask, ll_seg_mask), is_demo=True)

        # --- Lane Pixel Processing ---
        ll_seg_mask *= 255
        da_seg_mask *= 255
        y_h, x_w = ll_seg_mask.shape
        
        # Find starting points for DFS
        lane_points = []
        count = 0
        y_line = y_h // 2 + 50  # Scan line
        
        for i in range(0, x_w):
            value = ll_seg_mask[y_line][i]
            if value == 255:
                count += 1
            else:
                if count >= 5: # Found a potential lane start
                    lane_points.append(i - 2)
                count = 0
        
        # Find the two main lanes (widest gap)
        distance = 0
        left_lane = 0
        right_lane = 0
        for i in range(len(lane_points) - 1):
            if lane_points[i+1] - lane_points[i] > distance:
                distance = lane_points[i+1] - lane_points[i]
                left_lane = lane_points[i]
                right_lane = lane_points[i+1]
        
        lane_points = [left_lane, right_lane] # Keep only the two main lanes

        # --- DFS function (non-recursive) ---
        def dfs(mask, start_r, start_c, visited):
            stack = [(start_r, start_c)]
            collected_points = []
            h, w = mask.shape

            while stack:
                r, c = stack.pop()
                
                if (r, c) in visited:
                    continue
                if r < 0 or c < 0 or r >= h or c >= w:
                    continue
                if mask[r, c] != 255:
                    continue

                visited.add((r, c))
                collected_points.append((r, c))
        
                # 8-directional check (more robust for curves)
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        stack.append((r + dr, c + dc))
                        
            return collected_points
            
        # --- Collect pixels and fit polynomials ---
        visited = set()
        lanes_data = []
        
        for x in lane_points:
            if x > 0 and ll_seg_mask[y_line, x] == 255 and (y_line, x) not in visited:
                lane_pixels = dfs(ll_seg_mask, y_line, x, visited)
                lanes_data.append(lane_pixels)

        poly_fits = []  # store polynomial coefficients
        
        for idx, lane in enumerate(lanes_data):
            lane = np.array(lane)
            if len(lane) < 20: # Need enough points for a stable fit
                print(f"Lane {idx}: Too few points, skipping...")
                continue

            # Note: In images, y increases downward
            x = lane[:, 1]  # column index
            y = lane[:, 0]  # row index
            
            # **FIX:** We fit X as a function of Y: x = f(y)
            # This is much more stable for (mostly) vertical lanes
            # We use y directly, not y_inv, for simplicity.
            coeffs = np.polyfit(y, x, deg=2) # Fit x = a*y^2 + b*y + c
            poly_fits.append(coeffs)

        # --- Calculate Center Line ---
        # This is the "more accurate way" you asked for.
        center_line_coeffs = None
        if len(poly_fits) == 2:
            # We have left and right lanes
            coeffs_left = poly_fits[0]
            coeffs_right = poly_fits[1]
            
            # The center line's polynomial is the average of the two
            center_line_coeffs = (coeffs_left + coeffs_right) / 2
            
            # Add the center line to our list of lines to draw
            poly_fits.append(center_line_coeffs)
        elif len(poly_fits) == 3:
            # This handles the case where it was already calculated and appended
            center_line_coeffs = poly_fits[2]
        
            
        # --- Visualization of fitted lanes ---
        colors = [(0, 255, 0), (0, 255, 0), (255, 0, 0), (255, 255, 0)]  # R, G, B...
        
        for idx, coeffs in enumerate(poly_fits):
            # Generate Y-values for plotting
            # We'll plot from halfway down the screen to the bottom
            plot_y = np.linspace(y_h // 2, y_h - 1, num=100) # Image coordinates
            
            # Calculate the corresponding X-values using our x = f(y) model
            # x = a*y^2 + b*y + c
            x_vals_fit = np.polyval(coeffs, plot_y)
            
            # Combine X and Y (image) coordinates
            points = np.array([np.column_stack((x_vals_fit, plot_y))], dtype=np.int32)
            
            # Get color (Left=Red, Right=Green, Center=Blue)
            color = colors[idx % len(colors)]
            
            # Draw the polyline
            cv2.polylines(im0, points, isClosed=False, color=color, thickness=3)

        # --- THIS IS THE NEW LOGIC YOU ASKED FOR ---
        if center_line_coeffs is not None:
            # 1. Define car's current position (bottom-center of the frame)
            x_car = x_w // 2
            y_car = y_h - 1
            car_pos = (x_car, y_car)

            # 2. Define the destination point (on the center line at y=h/2)
            y_dest = y_h // 2 + 100
            
            # Use the polynomial x = f(y) to find the target x
            x_dest = np.polyval(center_line_coeffs, y_dest)
            dest_pos = (int(x_dest), int(y_dest))

            #Check for steering rotation
            font = cv2.FONT_HERSHEY_SIMPLEX
            org = (50, 50)
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            if int(x_dest) > x_car :
                cv2.putText(im0, 'Right', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
            elif int(x_dest) < x_car :
                cv2.putText(im0, 'Left', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
            else:
                cv2.putText(im0, 'Straight', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
            # 3. Draw the car's current orientation (straight line up)
            # (Color: Cyan)
            # cv2.line(im0, car_pos, (x_car, 0), (255, 255, 0), 2)

            # 4. Draw the "optimal path" line (the steering correction)
            # (Color: Magenta)
            cv2.line(im0, car_pos, dest_pos, (255, 0, 255), 3, cv2.LINE_AA)
            
            # 5. Draw the destination point as a circle
            # (Color: Magenta)
            cv2.circle(im0, dest_pos, 10, (255, 0, 255), -1)
            cv2.circle(im0, car_pos, 10, (255, 0, 255), -1)



        '''if im0.shape[1] != w or im0.shape[0] != h:
            im0 = cv2.resize(im0, (w, h))
        if im0.dtype != np.uint8:
            im0 = im0.astype(np.uint8)
        if not video_writer.isOpened():
            raise RuntimeError("❌ Failed to open video writer. Check codec or output path.")

        video_writer.write(im0)
        '''

        # --- Display Final Image ---
        cv2.imshow("YOLOPv2 Detection (GPU)", im0)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        # --- Time statistics ---
        inf_time.update(t2 - t1, img.size(0))
        nms_time.update(t4 - t3, img.size(0))
        waste_time.update(tw2 - tw1, img.size(0))
    # --- Release video writer ---
    # video_writer.release()

    print("\n[INFO] Inference finished.")
    print(f"Inference time: {inf_time.avg:.4f}s/frame, NMS time: {nms_time.avg:.4f}s/frame")
    print(f"Total time: {time.time() - t0:.3f}s")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    video_path = "data/output.avi"
    weights = "data/weights/yolopv2.pt"
    
    # Make sure your utils.utils module is accessible
    # (e.g., in the same directory or in your PYTHONPATH)
    try:
        detect_video(video_path, weights)
    except ImportError as e:
        print(f"\n[ERROR] Failed to import utils: {e}")
        print("Please make sure 'utils' directory is in the same folder or added to your PYTHONPATH.")
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")