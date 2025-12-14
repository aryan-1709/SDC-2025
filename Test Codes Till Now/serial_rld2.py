import time
import cv2
import torch
import numpy as np
import math
from utils.utils import (
    select_device, time_synchronized,
    split_for_trace_model, lane_line_mask,
    driving_area_mask, show_seg_result,
    non_max_suppression, scale_coords,
    plot_one_box, letterbox
)
import threading
import serial
import time
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1) 
time.sleep(2) # Allow time for the serial connection to establish

def serial_send(data):
    ser.write(data)

def serial_receive(data):
    data = ser.readline().decode('utf-8', errors='ignore').strip() 
    print(f"Received from Arduino: {data}")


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
        ##########################################################################
        # --- Preprocessing for bright sunlight and glare ---
        # 1. Convert to LAB color space to separate brightness from color
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 2. Adaptive histogram equalization on L-channel
        #    This enhances local contrast without blowing up highlights
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # 3. Recombine and convert back to BGR
        limg = cv2.merge((cl, a, b))
        frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # 4. Apply adaptive gamma correction (reduces glare from sunlight)
        #    Compute mean intensity and dynamically tune gamma
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_intensity = np.mean(gray)
        gamma = 1.5 if mean_intensity > 180 else 1.0 if mean_intensity > 120 else 0.8

        frame = np.clip(((frame / 255.0) ** (1.0 / gamma)) * 255, 0, 255).astype(np.uint8)

        # 5. Optional: shadow & highlight normalization
        #    Balances dark and bright zones for road surfaces
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.normalize(l, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        ##################################################################################
        frame_id+=1
        im0 = cv2.resize(frame, (1280, 720))
        h, w, _ = im0.shape
        im0[:h//2-80, :] = 0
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
            while stack:
                r, c = stack.pop()
                if (r, c) in visited:
                    continue
                if r < 0 or c < 0 or r >= mask.shape[0] or c >= mask.shape[1]:
                    continue
                if mask[r, c] != 255:
                    continue

                visited.add((r, c))
                collected_points.append((r, c))

                # move up, left, right
                stack.append((r - 1, c))     # up
                stack.append((r, c - 1))     # left
                stack.append((r, c + 1))     # right
            visited.remove((start_r, start_c))
            visited.remove((start_r, start_c-1))
            visited.remove((start_r, start_c+1))
            stack.append((start_r, start_c))
            while stack:
                r, c = stack.pop()
                if (r, c) in visited:
                    continue
                if r < 0 or c < 0 or r >= mask.shape[0] or c >= mask.shape[1]:
                    continue
                if mask[r, c] != 255:
                    continue

                visited.add((r, c))
                collected_points.append((r, c))

                # move up, left, right
                stack.append((r + 1, c))     # up
                stack.append((r, c - 1))     # left
                stack.append((r, c + 1))     # right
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

            ##################################################################
            # To find Angle
            # Define point C (same x as car, y = y_dest)
            c_pos = (x_car, int(y_dest))

            # Vectors from A (car) to B and A to C
            AB = (dest_pos[0] - x_car, dest_pos[1] - y_car)   # (dx_AB, dy_AB)
            AC = (c_pos[0] - x_car, c_pos[1] - y_car)         # (dx_AC, dy_AC) -> will be (0, y_dest - y_car)

            # Convert to numpy for convenience
            AB_v = np.array(AB, dtype=float)
            AC_v = np.array(AC, dtype=float)

            # --- numeric (unsigned) angle using dot product, safe clamping ---
            dot = float(np.dot(AB_v, AC_v))
            norms = (np.linalg.norm(AB_v) * np.linalg.norm(AC_v))
            if norms == 0:
                angle_deg = 0.0
                print(angle_deg)
            else:
                cosang = dot / norms
                # clamp to valid range to avoid numeric errors
                cosang = max(-1.0, min(1.0, cosang))
                angle_rad = math.acos(cosang)
                angle_deg = math.degrees(angle_rad)
                print(angle_deg)
            # --- signed angle (optional) using atan2: helpful for left/right sign ---
            # Note: image y increases downward. We invert y for Cartesian angle computation.
            def atan2_cart(v):
                return math.atan2(-v[1], v[0])  # '-v[1]' converts image coordinates to Cartesian

            ang_AB = atan2_cart(AB_v)
            ang_AC = atan2_cart(AC_v)
            signed_angle_rad = (ang_AB - ang_AC)
            # normalise into [-pi, pi]
            signed_angle_rad = (signed_angle_rad + math.pi) % (2*math.pi) - math.pi
            signed_angle_deg = math.degrees(signed_angle_rad)

            # --- Draw results on im0 ---
            # Text: show unsigned angle and signed angle (signed sign indicates rotation direction)
            angle_text = f"angle BAC: {angle_deg:.1f} deg"
            signed_text = f"signed: {signed_angle_deg:+.1f} deg"
            cv2.putText(im0, angle_text, (x_car - 150, y_car - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(im0, signed_text, (x_car - 150, y_car - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

            # Draw small arc to visualise angle (centered at A)
            # Compute start/end angles in degrees for drawing. Convert radians->degrees and normalize.
            start_deg = math.degrees(ang_AC)  # angle of AC
            end_deg   = math.degrees(ang_AB)  # angle of AB

            # Convert to OpenCV-friendly angles:
            # we already used image->Cartesian conversion for atan2_cart, but cv2.ellipse expects degrees measured
            # from +x axis with positive direction counter-clockwise in Cartesian. Because of coordinate flips,
            # this should be visually OK; if arc appears reversed, swap start_deg/end_deg.
            start_cv = (start_deg) % 360
            end_cv   = (end_deg) % 360

            # draw arc (ellipse) - tune axes size if needed
            arc_center = (x_car, y_car)
            axes = (40, 40)
            cv2.ellipse(im0, arc_center, axes, 0, start_cv, end_cv, (0, 255, 255), 2, cv2.LINE_AA)

            # Draw small helper lines from A to B and A to C
            cv2.line(im0, car_pos, dest_pos, (255, 0, 255), 2, cv2.LINE_AA)  # AB
            cv2.line(im0, car_pos, c_pos, (0, 255, 0), 2, cv2.LINE_AA)      # AC
            cv2.circle(im0, car_pos, 5, (0, 0, 255), -1)                    # A
            cv2.circle(im0, dest_pos, 4, (255, 0, 255), -1)                # B
            cv2.circle(im0, c_pos, 4, (0, 255, 0), -1)                     # C
            ################################################################

            #Check for steering rotation
            font = cv2.FONT_HERSHEY_SIMPLEX
            org = (150, 150)
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            angle = str(int(signed_angle_deg))
            angle+="\n"
            thread1 = threading.Thread(target=serial_send, args=(b"hello",)) # 'b' prefix converts string to bytes
            thread1.start()
            thread1.join()

            # if int(x_dest) > x_car and abs(x_dest-x_car) > 20:
            #     cv2.putText(im0, 'Right', org, font, 
            #        fontScale, color, thickness, cv2.LINE_AA)
            #     thread = threading.Thread(target=serial_send, args=(b"01\n",)) # 'b' prefix converts string to bytes
            #     thread.start()
            #     thread.join()
            # elif int(x_dest) < x_car and abs(x_dest-x_car) > 20 :
            #     cv2.putText(im0, 'Left', org, font, 
            #        fontScale, color, thickness, cv2.LINE_AA)
            #     thread = threading.Thread(target=serial_send, args=(b"10\n",)) # 'b' prefix converts string to bytes
            #     thread.start()
            #     thread.join()
            # else:
            #     cv2.putText(im0, 'Straight', org, font, 
            #        fontScale, color, thickness, cv2.LINE_AA)
            #     thread = threading.Thread(target=serial_send, args=(b"11\n",)) # 'b' prefix converts string to bytes
            #     thread.start()
            #     thread.join()
            
            
            thread = threading.Thread(target=serial_receive, args=(b"\n",)) # 'b' prefix converts string to bytes
            thread.start()
            thread.join()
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