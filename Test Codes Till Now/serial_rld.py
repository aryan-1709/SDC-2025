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
import serial
import time
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1) 
time.sleep(2) # Allow time for the serial connection to establish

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
        h, w, _ = im0.shape
        # im0[:h//2, :] = 0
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

        da_seg_mask[:] = 0

        # --- Combine masks on original image ---
        show_seg_result(im0, (da_seg_mask, ll_seg_mask), is_demo=True)

        # --- Draw bounding boxes for detections ---
        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
            for *xyxy, conf, cls in det:
                label = f'{int(cls)} {conf:.2f}'
                plot_one_box(xyxy, im0, label=label, line_thickness=2)

        ll_seg_mask *= 255
        da_seg_mask *= 255
        y_h, x_w = ll_seg_mask.shape
        
        # Find starting points for DFS
        lane_points = []
        count = 0
        y_line = y_h // 2 - 50  # Scan line
        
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
            plot_y = np.linspace(y_h // 3, y_h - 1, num=100) # Image coordinates
            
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
            org = (150, 150)
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            if int(x_dest) > x_car :
                cv2.putText(im0, 'Right', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
                ser.write(b'Right\n') # 'b' prefix converts string to bytes+
            elif int(x_dest) < x_car :
                cv2.putText(im0, 'Left', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
                ser.write(b'Left\n')
            else:
                cv2.putText(im0, 'Straight', org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
                ser.write(b'Straight\n')
            data = ser.readline().decode('utf-8').strip() 
            print(f"Received from Arduino: {data}")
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