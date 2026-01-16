import os
import sys
import time
import cv2
import numpy as np
from typing import List, Any
from enum import Enum, unique
import tkinter as tk
from tkinter import filedialog
import threading
import modules.globals

# Type aliases
Face = object
Frame = np.ndarray

@unique
class PlayMode(Enum):
    """FPS-dependent playback behaviour"""
    VIDEO = 'RESTART_CMD'     # sleep until next frame time
    REALTIME = 'SHUTDOWN_CMD' # skip frames to catch up


def safe_normalize(vector):
    """Safely normalize a vector to unit length"""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def apply_color_transfer(source, target):
    """
    Apply color transfer from target to source image
    """
    source = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype("float32")
    target = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype("float32")

    source_mean, source_std = cv2.meanStdDev(source)
    target_mean, target_std = cv2.meanStdDev(target)

    # Reshape mean and std to be broadcastable
    source_mean = source_mean.reshape(1, 1, 3)
    source_std = source_std.reshape(1, 1, 3)
    target_mean = target_mean.reshape(1, 1, 3)
    target_std = target_std.reshape(1, 1, 3)

    # Perform the color transfer with protection against zero stddev
    # replace any zero stds with 1.0 to avoid division by zero
    safe_source_std = np.where(source_std == 0, 1.0, source_std)
    source = (source - source_mean) * (target_std / safe_source_std) + target_mean

    return cv2.cvtColor(np.clip(source, 0, 255).astype("uint8"), cv2.COLOR_LAB2BGR)

def create_face_mask(face: Face, frame: Frame) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    landmarks = face.landmark_2d_106
    if landmarks is not None:
        # Convert landmarks to int32
        landmarks = landmarks.astype(np.int32)

        # Extract facial features
        right_side_face = landmarks[0:16]
        left_side_face = landmarks[17:32]

        # Create a slightly larger convex hull for padding
        face_outline = np.vstack([right_side_face, left_side_face])
        hull = cv2.convexHull(face_outline)
        # compute padding from width distance, guard against zero
        padding = int(np.linalg.norm(right_side_face[0] - left_side_face[-1]) * 0.05)
        hull_padded = []
        center = np.mean(face_outline, axis=0)
        for point in hull:
            x, y = point[0]
            direction = np.array([x, y]) - center
            # safe normalize
            direction = safe_normalize(direction)
            padded_point = np.array([x, y]) + direction * padding
            hull_padded.append(padded_point)

        hull_padded = np.array(hull_padded, dtype=np.int32)

        # Fill the padded convex hull
        cv2.fillConvexPoly(mask, hull_padded, 255)

        # Smooth the mask edges
        mask = cv2.GaussianBlur(mask, (5, 5), 3)

    return mask

def create_lower_mouth_mask(
    face: Face, frame: Frame
) -> tuple:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mouth_cutout = None
    lower_lip_polygon = None
    # Ensure bbox variables exist even if landmarks is None
    min_x = min_y = max_x = max_y = 0
    landmarks = face.landmark_2d_106
    if landmarks is not None:
        lower_lip_order = [
            65, 66, 62, 70, 69, 18, 19, 20, 21, 22, 23, 24,
            0, 8, 7, 6, 5, 4, 3, 2, 65,
        ]
        lower_lip_landmarks = landmarks[lower_lip_order].astype(np.float32)

        # Calculate the center of the landmarks
        center = np.mean(lower_lip_landmarks, axis=0)

        # Expand the landmarks outward using the mouth_mask_size
        expansion_factor = (
            1 + modules.globals.mask_down_size * modules.globals.mouth_mask_size
        )
        expanded_landmarks = (lower_lip_landmarks - center) * expansion_factor + center

        # Extend the top lip part
        toplip_indices = [20, 0, 1, 2, 3, 4, 5]
        toplip_extension = (
            modules.globals.mask_size * modules.globals.mouth_mask_size * 0.5
        )
        for idx in toplip_indices:
            direction = expanded_landmarks[idx] - center
            # protect against zero-length direction
            norm = np.linalg.norm(direction)
            if norm != 0:
                direction = direction / norm
                expanded_landmarks[idx] += direction * toplip_extension

        # Extend the bottom part (chin area)
        chin_indices = [11, 12, 13, 14, 15, 16]
        chin_extension = 2 * 0.2
        for idx in chin_indices:
            expanded_landmarks[idx][1] += (
                expanded_landmarks[idx][1] - center[1]
            ) * chin_extension

        # Convert back to integer coordinates
        expanded_landmarks = expanded_landmarks.astype(np.int32)

        # Calculate bounding box for the expanded lower mouth
        min_x, min_y = np.min(expanded_landmarks, axis=0)
        max_x, max_y = np.max(expanded_landmarks, axis=0)

        # Add some padding to the bounding box
        padding = int((max_x - min_x) * 0.1)
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        max_x = min(frame.shape[1], max_x + padding)
        max_y = min(frame.shape[0], max_y + padding)

        # Ensure the bounding box dimensions are valid
        if max_x <= min_x or max_y <= min_y:
            if (max_x - min_x) <= 1:
                max_x = min_x + 1
            if (max_y - min_y) <= 1:
                max_y = min_y + 1

        # Create the mask
        mask_roi = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
        cv2.fillPoly(mask_roi, [expanded_landmarks - [min_x, min_y]], 255)

        # Apply Gaussian blur to soften the mask edges
        mask_roi = cv2.GaussianBlur(mask_roi, (15, 15), 5)

        # Place the mask ROI in the full-sized mask
        mask[min_y:max_y, min_x:max_x] = mask_roi

        # Extract the masked area from the frame
        mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()

        # Return the expanded lower lip polygon in original frame coordinates
        lower_lip_polygon = expanded_landmarks

    return mask, mouth_cutout, (min_x, min_y, max_x, max_y), lower_lip_polygon

def create_eyes_mask(face: Face, frame: Frame) -> tuple:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    eyes_cutout = None
    eyes_polygon = None
    min_x = min_y = max_x = max_y = 0
    landmarks = face.landmark_2d_106
    if landmarks is not None:
        # Left eye landmarks (87-96) and right eye landmarks (33-42)
        left_eye = landmarks[87:96]
        right_eye = landmarks[33:42]
        
        # Calculate centers and dimensions for each eye
        left_eye_center = np.mean(left_eye, axis=0).astype(np.int32)
        right_eye_center = np.mean(right_eye, axis=0).astype(np.int32)
        
        # Calculate eye dimensions with size adjustment
        def get_eye_dimensions(eye_points):
            x_coords = eye_points[:, 0]
            y_coords = eye_points[:, 1]
            width = int((np.max(x_coords) - np.min(x_coords)) * (1 + modules.globals.mask_down_size * modules.globals.eyes_mask_size))
            height = int((np.max(y_coords) - np.min(y_coords)) * (1 + modules.globals.mask_down_size * modules.globals.eyes_mask_size))
            return width, height
        
        left_width, left_height = get_eye_dimensions(left_eye)
        right_width, right_height = get_eye_dimensions(right_eye)
        
        # Add extra padding
        padding = int(max(left_width, right_width) * 0.2)
        
        # Calculate bounding box for both eyes
        min_x = min(left_eye_center[0] - left_width//2, right_eye_center[0] - right_width//2) - padding
        max_x = max(left_eye_center[0] + left_width//2, right_eye_center[0] + right_width//2) + padding
        min_y = min(left_eye_center[1] - left_height//2, right_eye_center[1] - right_height//2) - padding
        max_y = max(left_eye_center[1] + left_height//2, right_eye_center[1] + right_height//2) + padding
        
        # Ensure coordinates are within frame bounds
        min_x = max(0, min_x)
        min_y = max(0, min_y)
        max_x = min(frame.shape[1], max_x)
        max_y = min(frame.shape[0], max_y)
        
        # Create mask for the eyes region
        mask_roi = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
        
        # Draw ellipses for both eyes
        left_center = (left_eye_center[0] - min_x, left_eye_center[1] - min_y)
        right_center = (right_eye_center[0] - min_x, right_eye_center[1] - min_y)
        
        # Calculate axes lengths (half of width and height)
        left_axes = (left_width//2, left_height//2)
        right_axes = (right_width//2, right_height//2)
        
        # Draw filled ellipses
        cv2.ellipse(mask_roi, left_center, left_axes, 0, 0, 360, 255, -1)
        cv2.ellipse(mask_roi, right_center, right_axes, 0, 0, 360, 255, -1)
        
        # Apply Gaussian blur to soften mask edges
        mask_roi = cv2.GaussianBlur(mask_roi, (15, 15), 5)
        
        # Place the mask ROI in the full-sized mask
        mask[min_y:max_y, min_x:max_x] = mask_roi
        
        # Extract the masked area from the frame
        eyes_cutout = frame[min_y:max_y, min_x:max_x].copy()
        
        # Create polygon points for visualization
        def create_ellipse_points(center, axes):
            t = np.linspace(0, 2*np.pi, 32)
            x = center[0] + axes[0] * np.cos(t)
            y = center[1] + axes[1] * np.sin(t)
            return np.column_stack((x, y)).astype(np.int32)
        
        # Generate points for both ellipses
        left_points = create_ellipse_points((left_eye_center[0], left_eye_center[1]), (left_width//2, left_height//2))
        right_points = create_ellipse_points((right_eye_center[0], right_eye_center[1]), (right_width//2, right_height//2))
        
        # Combine points for both eyes
        eyes_polygon = np.vstack([left_points, right_points])
        
    return mask, eyes_cutout, (min_x, min_y, max_x, max_y), eyes_polygon if 'eyes_polygon' in locals() else np.array([])

def create_curved_eyebrow(points):
    if len(points) >= 5:
        try:
            # Sort points by x-coordinate
            sorted_idx = np.argsort(points[:, 0])
            sorted_points = points[sorted_idx]

            # Calculate dimensions
            x_min, y_min = np.min(sorted_points, axis=0)
            x_max, y_max = np.max(sorted_points, axis=0)
            width = x_max - x_min
            height = y_max - y_min

            # Create more points for smoother curve
            num_points = 50
            x = np.linspace(x_min, x_max, num_points)

            # Fit quadratic curve through points for more natural arch
            coeffs = np.polyfit(sorted_points[:, 0], sorted_points[:, 1], 2)
            y = np.polyval(coeffs, x)

            # Increased offsets to create more separation
            top_offset = height * 0.5
            bottom_offset = height * 0.2

            # Create smooth curves
            top_curve = y - top_offset
            bottom_curve = y + bottom_offset

            # Create curved endpoints with more pronounced taper
            end_points = 5
            start_x = np.linspace(x[0] - width * 0.15, x[0], end_points)
            end_x = np.linspace(x[-1], x[-1] + width * 0.15, end_points)

            # Create tapered ends
            start_curve = np.column_stack((
                start_x,
                np.linspace(bottom_curve[0], top_curve[0], end_points)
            ))
            end_curve = np.column_stack((
                end_x,
                np.linspace(bottom_curve[-1], top_curve[-1], end_points)
            ))

            # Combine all points to form a smooth contour
            contour_points = np.vstack([
                start_curve,
                np.column_stack((x, top_curve)),
                end_curve,
                np.column_stack((x[::-1], bottom_curve[::-1]))
            ])

            # Add slight padding for better coverage
            center = np.mean(contour_points, axis=0)
            vectors = contour_points - center
            padded_points = center + vectors * 1.2

            return padded_points
        except Exception:
            return points
    return points

def create_eyebrows_mask(face: Face, frame: Frame) -> tuple:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    eyebrows_cutout = None
    eyebrows_polygon = None
    min_x = min_y = max_x = max_y = 0
    landmarks = face.landmark_2d_106
    if landmarks is not None:
        # Left eyebrow landmarks (97-105) and right eyebrow landmarks (43-51)
        left_eyebrow = landmarks[97:105].astype(np.float32)
        right_eyebrow = landmarks[43:51].astype(np.float32)
        
        # Calculate centers and dimensions for each eyebrow
        left_center = np.mean(left_eyebrow, axis=0)
        right_center = np.mean(right_eyebrow, axis=0)
        
        # Calculate bounding box with padding adjusted by size
        all_points = np.vstack([left_eyebrow, right_eyebrow])
        padding_factor = modules.globals.eyebrows_mask_size
        min_x = np.min(all_points[:, 0]) - 25 * padding_factor
        max_x = np.max(all_points[:, 0]) + 25 * padding_factor
        min_y = np.min(all_points[:, 1]) - 20 * padding_factor
        max_y = np.max(all_points[:, 1]) + 15 * padding_factor
        
        # Ensure coordinates are within frame bounds
        min_x = max(0, int(min_x))
        min_y = max(0, int(min_y))
        max_x = min(frame.shape[1], int(max_x))
        max_y = min(frame.shape[0], int(max_y))
        
        # Create mask for the eyebrows region
        mask_roi = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
        
        try:
            # Convert points to local coordinates
            left_local = left_eyebrow - [min_x, min_y]
            right_local = right_eyebrow - [min_x, min_y]
            
            # Generate eyebrow shapes
            left_shape = create_curved_eyebrow(left_local)
            right_shape = create_curved_eyebrow(right_local)

            # Draw filled shapes into mask_roi (ensure int32)
            try:
                cv2.fillPoly(mask_roi, [left_shape.astype(np.int32)], 255)
                cv2.fillPoly(mask_roi, [right_shape.astype(np.int32)], 255)
            except Exception:
                # fallback: draw simple polygons
                cv2.fillPoly(mask_roi, [left_local.astype(np.int32)], 255)
                cv2.fillPoly(mask_roi, [right_local.astype(np.int32)], 255)
            
            # Apply multi-stage blurring for natural feathering (after drawing)
            mask_roi = cv2.GaussianBlur(mask_roi, (21, 21), 7)
            mask_roi = cv2.GaussianBlur(mask_roi, (11, 11), 3)
            mask_roi = cv2.GaussianBlur(mask_roi, (5, 5), 1)
            
            # Normalize mask values safely
            if mask_roi.max() > 0:
                mask_roi = cv2.normalize(mask_roi, None, 0, 255, cv2.NORM_MINMAX)
            
            # Place the mask ROI in the full-sized mask
            mask[min_y:max_y, min_x:max_x] = mask_roi
            
            # Extract the masked area from the frame
            eyebrows_cutout = frame[min_y:max_y, min_x:max_x].copy()
            
            # Combine points for visualization
            eyebrows_polygon = np.vstack([
                left_shape + [min_x, min_y],
                right_shape + [min_x, min_y]
            ]).astype(np.int32)
            
        except Exception as e:
            # Fallback to simple polygons if curve fitting fails
            left_local = left_eyebrow - [min_x, min_y]
            right_local = right_eyebrow - [min_x, min_y]
            cv2.fillPoly(mask_roi, [left_local.astype(np.int32)], 255)
            cv2.fillPoly(mask_roi, [right_local.astype(np.int32)], 255)
            mask_roi = cv2.GaussianBlur(mask_roi, (21, 21), 7)
            mask[min_y:max_y, min_x:max_x] = mask_roi
            eyebrows_cutout = frame[min_y:max_y, min_x:max_x].copy()
            eyebrows_polygon = np.vstack([left_eyebrow, right_eyebrow]).astype(np.int32)
        
    return mask, eyebrows_cutout, (min_x, min_y, max_x, max_y), eyebrows_polygon if 'eyebrows_polygon' in locals() else np.array([])

def apply_mask_area(
    frame: np.ndarray,
    cutout: np.ndarray,
    box: tuple,
    face_mask: np.ndarray,
    polygon: np.ndarray,
) -> np.ndarray:
    min_x, min_y, max_x, max_y = box
    box_width = max_x - min_x
    box_height = max_y - min_y

    if (
        cutout is None
        or box_width is None
        or box_height is None
        or face_mask is None
        or polygon is None
    ):
        return frame

    try:
        resized_cutout = cv2.resize(cutout, (box_width, box_height))
        roi = frame[min_y:max_y, min_x:max_x]

        if roi.shape != resized_cutout.shape:
            resized_cutout = cv2.resize(
                resized_cutout, (roi.shape[1], roi.shape[0])
            )

        color_corrected_area = apply_color_transfer(resized_cutout, roi)

        # Create mask for the area
        polygon_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        
        # Split points for left and right parts if needed
        if len(polygon) > 50:
            mid_point = len(polygon) // 2
            left_points = polygon[:mid_point] - [min_x, min_y]
            right_points = polygon[mid_point:] - [min_x, min_y]
            cv2.fillPoly(polygon_mask, [left_points.astype(np.int32)], 255)
            cv2.fillPoly(polygon_mask, [right_points.astype(np.int32)], 255)
        else:
            adjusted_polygon = (polygon - [min_x, min_y]).astype(np.int32)
            if adjusted_polygon.size > 0:
                cv2.fillPoly(polygon_mask, [adjusted_polygon], 255)

        # Apply strong initial feathering
        polygon_mask = cv2.GaussianBlur(polygon_mask, (21, 21), 7)

        # Apply additional feathering
        feather_amount = min(
            30,
            max(1, box_width // max(1, modules.globals.mask_feather_ratio)),
            max(1, box_height // max(1, modules.globals.mask_feather_ratio)),
        )
        feathered_mask = cv2.GaussianBlur(polygon_mask.astype(float), (0, 0), float(feather_amount))
        max_val = feathered_mask.max() if feathered_mask.size else 0
        if max_val <= 0:
            return frame
        feathered_mask = feathered_mask / max_val

        # Apply additional smoothing to the mask edges
        feathered_mask = cv2.GaussianBlur(feathered_mask, (5, 5), 1)

        face_mask_roi = face_mask[min_y:max_y, min_x:max_x]
        combined_mask = feathered_mask * (face_mask_roi / 255.0)

        combined_mask = combined_mask[:, :, np.newaxis]
        blended = (
            color_corrected_area * combined_mask + roi * (1 - combined_mask)
        ).astype(np.uint8)

        # Apply face mask to blended result
        face_mask_3channel = (
            np.repeat(face_mask_roi[:, :, np.newaxis], 3, axis=2) / 255.0
        )
        final_blend = blended * face_mask_3channel + roi * (1 - face_mask_3channel)

        frame[min_y:max_y, min_x:max_x] = final_blend.astype(np.uint8)
    except Exception as e:
        pass

    return frame

def draw_mask_visualization(
    frame: Frame,
    mask_data: tuple,
    label: str,
    draw_method: str = "polygon"
) -> Frame:
    mask, cutout, (min_x, min_y, max_x, max_y), polygon = mask_data

    vis_frame = frame.copy()

    # Ensure coordinates are within frame bounds
    height, width = vis_frame.shape[:2]
    min_x, min_y = max(0, min_x), max(0, min_y)
    max_x, max_y = min(width, max_x), min(height, max_y)

    if draw_method == "ellipse" and len(polygon) > 50:
        # Split points for left and right parts
        mid_point = len(polygon) // 2
        left_points = polygon[:mid_point]
        right_points = polygon[mid_point:]
        
        try:
            # Fit ellipses to points - need at least 5 points
            if len(left_points) >= 5 and len(right_points) >= 5:
                # Convert points to the correct format for ellipse fitting
                left_points = left_points.astype(np.float32)
                right_points = right_points.astype(np.float32)
                
                # Fit ellipses
                left_ellipse = cv2.fitEllipse(left_points)
                right_ellipse = cv2.fitEllipse(right_points)
                
                # Draw the ellipses
                cv2.ellipse(vis_frame, left_ellipse, (0, 255, 0), 2)
                cv2.ellipse(vis_frame, right_ellipse, (0, 255, 0), 2)
        except Exception as e:
            # If ellipse fitting fails, draw simple rectangles as fallback
            left_rect = cv2.boundingRect(left_points)
            right_rect = cv2.boundingRect(right_points)
            cv2.rectangle(vis_frame, 
                        (left_rect[0], left_rect[1]), 
                        (left_rect[0] + left_rect[2], left_rect[1] + left_rect[3]), 
                        (0, 255, 0), 2)
            cv2.rectangle(vis_frame,
                        (right_rect[0], right_rect[1]),
                        (right_rect[0] + right_rect[2], right_rect[1] + right_rect[3]),
                        (0, 255, 0), 2)
    else:  # For mouth and eyebrows
        # Draw the polygon
        if len(polygon) > 50:
            mid_point = len(polygon) // 2
            left_points = polygon[:mid_point]
            right_points = polygon[mid_point:]
            cv2.polylines(vis_frame, [left_points], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.polylines(vis_frame, [right_points], True, (0, 255, 0), 2, cv2.LINE_AA)
        else:
            cv2.polylines(vis_frame, [polygon], True, (0, 255, 0), 2, cv2.LINE_AA)

    # Add label
    cv2.putText(
        vis_frame,
        label,
        (min_x, min_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    return vis_frame 


def clear_console():
    os.system('cls' if os.name in ('nt', 'dos') else 'clear')


def frame2ascii(
    frame: np.ndarray,
    black2white_chars: List[str],
    black2white_ansi_colors: List[int]
) -> np.ndarray:
    if frame.ndim != 2:
        raise ValueError(f"Frame should be grayscale 2D, got shape: {frame.shape}")
    return np.vectorize(
        lambda pix: colorize_text_gray(
            pix2ascii_gray(pix, black2white_chars),
            pix,
            black2white_ansi_colors
        )
    )(frame)


def pix2ascii_gray(pix: int, chars: List[str]) -> str:
    step = 255 / len(chars)
    idx = min(int(pix / step), len(chars) - 1)
    return chars[idx]


def colorize_text_gray(
    text: str,
    gray_value: int,
    ansi_colors: List[int]
) -> str:
    step = 255 / len(ansi_colors)
    color_idx = min(int(gray_value / step), len(ansi_colors) - 1)
    color_code = ansi_colors[color_idx]
    return f"\033[{color_code};1m{text}\033[0m"


def print_video_frame_ascii(frame: np.ndarray):
    if frame.ndim != 2:
        raise ValueError(f"Expected 2D array, got {frame.shape}")
    frame_str = '\n'.join(''.join(row) for row in frame)
    clear_console()
    print(frame_str, flush=True)


def show_static_image_ascii(
    image_path: str,
    chars: List[str],
    colors: List[int],
    height: int,
    width: int
):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Cannot load image → {image_path}")
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)
    ascii_frame = frame2ascii(resized, chars, colors)
    frame_str = '\n'.join(''.join(row) for row in ascii_frame)
    clear_console()
    print(frame_str, flush=True)
    print("\n" + "─" * 60)
    print("Image displayed as ASCII art. Press Enter to return...")
    input()


def frame2ascii_regions(
    frame: np.ndarray,
    default_chars: List[str],
    eyes_chars: List[str],
    mouth_chars: List[str],
    default_colors: List[int],
    eyes_colors: List[int],
    mouth_colors: List[int],
    eyes_mask: np.ndarray,
    mouth_mask: np.ndarray,
    threshold: int = 5  # lowered threshold for blurred masks
) -> np.ndarray:
    """
    Convert grayscale 2D frame to an array of colored ASCII chars selecting
    ramp per-pixel according to eyes_mask / mouth_mask.
    - masks expected same shape as frame, uint8 [0..255].
    - priority: mouth_mask > eyes_mask > default.
    """
    if frame.ndim != 2:
        raise ValueError(f"frame must be grayscale 2D, got {frame.shape}")
    h, w = frame.shape
    out = [[None] * w for _ in range(h)]
    for y in range(h):
        row_pix = frame[y]
        row_eyes = eyes_mask[y]
        row_mouth = mouth_mask[y]
        for x in range(w):
            pix = int(row_pix[x])
            if row_mouth[x] >= threshold:
                ch = pix2ascii_gray(pix, mouth_chars)
                out[y][x] = colorize_text_gray(ch, pix, mouth_colors)
            elif row_eyes[x] >= threshold:
                ch = pix2ascii_gray(pix, eyes_chars)
                out[y][x] = colorize_text_gray(ch, pix, eyes_colors)
            else:
                ch = pix2ascii_gray(pix, default_chars)
                out[y][x] = colorize_text_gray(ch, pix, default_colors)
    # return a proper numpy array of strings (not object dtype) for consistent printing
    return np.array(out, dtype=str)

# ───────────────────────────────────────────────────────────────
#                           TKINTER GUI
# ───────────────────────────────────────────────────────────────

class AsciiCamGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ASCII Webcam Player")
        self.root.geometry("420x340")
        self.root.resizable(False, False)

        self.running = False
        self.stop_event = None
        self.thread = None

        tk.Label(root, text="ASCII Webcam / Video Player", font=("Segoe UI", 13, "bold")).pack(pady=15)

        frame = tk.Frame(root)
        frame.pack(pady=5)
        tk.Label(frame, text="FPS:").pack(side="left", padx=5)
        self.fps_var = tk.IntVar(value=30)
        tk.Spinbox(frame, from_=5, to=60, textvariable=self.fps_var, width=6).pack(side="left")

        tk.Label(root, text="Press START to begin", fg="#555").pack(pady=10)

        self.btn_start = tk.Button(
            root, text="START WEBCAM", command=self.start,
            width=18, bg="#4CAF50", fg="white",
            font=("Segoe UI", 11, "bold")
        )
        self.btn_start.pack(pady=8)

        self.btn_stop = tk.Button(
            root, text="STOP", command=self.stop,
            width=18, bg="#f44336", fg="white",
            font=("Segoe UI", 11, "bold"),
            state="disabled"
        )
        self.btn_stop.pack(pady=8)

        tk.Button(
            root,
            text="Show Image as ASCII",
            command=self.show_image,
            width=18,
            bg="#9C27B0",
            fg="white",
            font=("Segoe UI", 11, "bold")
        ).pack(pady=12)

        tk.Label(root, text="(close window = stop everything)", fg="gray50", font=("Segoe UI", 9)).pack(pady=10)

    def start(self):
        if self.running:
            return

        try:
            term = os.get_terminal_size()
            h, w = max(20, term.lines - 4), max(60, term.columns - 4)
        except:
            h, w = 35, 100

        chars = list(" .:-=+*%@#MW&8%B@$")
        colors = list(range(30, 38))

        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=play_in_terminal,
            args=(
                0,
                chars,
                colors,
                h,
                w,
                PlayMode.REALTIME,
                self.fps_var.get(),
                self.stop_event
            ),
            daemon=True
        )

        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        clear_console()
        self.thread.start()

    def stop(self):
        if not self.running:
            return
        self.stop_event.set()
        self.running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def show_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not file_path:
            return

        try:
            term = os.get_terminal_size()
            h, w = max(20, term.lines - 6), max(60, term.columns - 4)
        except:
            h, w = 35, 100

        # Deterministically pick a ramp based on the file path hash so the
        # selection is stable and won't randomly "hide" visuals or functions.
        ramp_idx = abs(hash(file_path)) % len(RAMP_SETS)
        chars = RAMP_SETS[ramp_idx]
        colors = list(range(30, 38))

        clear_console()
        show_static_image_ascii(file_path, chars, colors, h, w)


RAMP_SETS = [
    # 0 - Very compact, strong contrast (good for small terminals)
    list(" .:-=+*#%@"),

    # 1 - Classic short ramp - very popular & reliable
    list(" .:-=+*#%@8"),

    # 2 - Balanced medium length (most recommended default)
    list(" .'`^\",:;Il!i><~+_-?][}{1)(|\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"),

    # 3 - High detail, very smooth transition (best for big terminals / high resolution)
    list("   .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"),

    # 4 - Blocky / solid style (very readable on dark background)
    list(" ░▒▓█"),

    # 5 - Inverted block style (good for light terminals)
    list("█▓▒░ "),

    # 6 - Minimal but very clean modern look
    list(" .•○●"),

    # 7 - Extended smooth ramp (very good visual steps)
    list(" .,:;i1tfLCG08@"),
]

FACE_ENHANCER = None
THREAD_SEMAPHORE = threading.Semaphore()
THREAD_LOCK = threading.Lock()
NAME = "DLC.FACE-ENHANCER"

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models"
)


def pre_check() -> bool:
    download_directory_path = models_dir
    conditional_download(
        download_directory_path,
        [
            "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
        ],
    )
    return True


def pre_start() -> bool:
    if not is_image(modules.globals.target_path) and not is_video(
        modules.globals.target_path
    ):
        update_status("Select an image or video for target path.", NAME)
        return False
    return True


def get_face_enhancer() -> Any:
    """
    Initializes and returns the GFPGAN face enhancer instance,
    prioritizing CUDA, then MPS (Mac), then CPU.
    """
    global FACE_ENHANCER

    # Import heavy / optional dependencies locally to avoid import-time crashes
    try:
        import torch
        import platform
        import gfpgan
    except Exception as e:
        # Provide a clear runtime error rather than failing with NameError later
        raise RuntimeError(f"{NAME}: Missing required dependency (torch/gfpgan/platform). Install required packages. ({e})")

    with THREAD_LOCK:
        if FACE_ENHANCER is None:
            model_path = os.path.join(models_dir, "GFPGANv1.4.pth")
            device = None
            try:
                # Priority 1: CUDA
                if torch.cuda.is_available():
                    device = torch.device("cuda")
                    print(f"{NAME}: Using CUDA device.")
                # Priority 2: MPS (Mac)
                elif platform.system() == "Darwin" and torch.backends.mps.is_available():
                    device = torch.device("mps")
                    print(f"{NAME}: Using MPS device.")
                # Priority 3: CPU
                else:
                    device = torch.device("cpu")
                    print(f"{NAME}: Using CPU device.")

                FACE_ENHANCER = gfpgan.GFPGANer(
                    model_path=model_path,
                    upscale=1,  # upscale=1 means enhancement only, no resizing
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None,
                    device=device
                )
                print(f"{NAME}: GFPGANer initialized successfully on {device}.")

            except Exception as e:
                print(f"{NAME}: Error initializing GFPGANer: {e}")
                # Fallback to CPU if initialization with GPU fails for some reason
                if device is not None and device.type != 'cpu':
                    print(f"{NAME}: Falling back to CPU due to error.")
                    try:
                        device = torch.device("cpu")
                        FACE_ENHANCER = gfpgan.GFPGANer(
                            model_path=model_path,
                            upscale=1,
                            arch='clean',
                            channel_multiplier=2,
                            bg_upsampler=None,
                            device=device
                        )
                        print(f"{NAME}: GFPGANer initialized successfully on CPU after fallback.")
                    except Exception as fallback_e:
                         print(f"{NAME}: FATAL: Could not initialize GFPGANer even on CPU: {fallback_e}")
                         FACE_ENHANCER = None # Ensure it's None if totally failed
                else:
                    # If it failed even on the first CPU attempt or device was already CPU
                     print(f"{NAME}: FATAL: Could not initialize GFPGANer on CPU: {e}")
                     FACE_ENHANCER = None # Ensure it's None if totally failed


    # Check if enhancer is still None after attempting initialization
    if FACE_ENHANCER is None:
        raise RuntimeError(f"{NAME}: Failed to initialize GFPGANer. Check logs for errors.")

    return FACE_ENHANCER


def enhance_face(temp_frame: Frame) -> Frame:
    """Enhances faces in a single frame using the global GFPGANer instance."""
    # Ensure enhancer is ready
    enhancer = get_face_enhancer()
    try:
        with THREAD_SEMAPHORE:
            # The enhance method returns: _, restored_faces, restored_img
            _, _, restored_img = enhancer.enhance(
                temp_frame,
                has_aligned=False, # Assume faces are not pre-aligned
                only_center_face=False, # Enhance all detected faces
                paste_back=True # Paste enhanced faces back onto the original image
            )
        # GFPGAN might return None if no face is detected or an error occurs
        if restored_img is None:
            # print(f"{NAME}: Warning: GFPGAN enhancement returned None. Returning original frame.")
            return temp_frame
        return restored_img
    except Exception as e:
        print(f"{NAME}: Error during face enhancement: {e}")
        # Return the original frame in case of error during enhancement
        return temp_frame


def process_frame(source_face: Face | None, temp_frame: Frame) -> Frame:
    """Processes a frame: enhances face if detected."""
    # We don't strictly need source_face for enhancement only
    # Check if any face exists to potentially save processing time, though GFPGAN also does detection.
    # For simplicity and ensuring enhancement is attempted if possible, we can rely on enhance_face.
    # target_face = get_one_face(temp_frame) # This gets only ONE face
    # If you want to enhance ONLY if a face is detected by your *own* analyser first:
    # has_face = get_one_face(temp_frame) is not None # Or use get_many_faces
    # if has_face:
    #     temp_frame = enhance_face(temp_frame)
    # else: # Enhance regardless, let GFPGAN handle detection
    temp_frame = enhance_face(temp_frame)
    return temp_frame


def process_frames(
    source_path: str | None, temp_frame_paths: List[str], progress: Any = None
) -> None:
    """Processes multiple frames from file paths."""
    for temp_frame_path in temp_frame_paths:
        if not os.path.exists(temp_frame_path):
            print(f"{NAME}: Warning: Frame path not found {temp_frame_path}, skipping.")
            if progress:
                progress.update(1)
            continue

        temp_frame = cv2.imread(temp_frame_path)
        if temp_frame is None:
            print(f"{NAME}: Warning: Failed to read frame {temp_frame_path}, skipping.")
            if progress:
                progress.update(1)
            continue

        result_frame = process_frame(None, temp_frame)
        cv2.imwrite(temp_frame_path, result_frame)
        if progress:
            progress.update(1)


def process_image(source_path: str | None, target_path: str, output_path: str) -> None:
    """Processes a single image file."""
    target_frame = cv2.imread(target_path)
    if target_frame is None:
        print(f"{NAME}: Error: Failed to read target image {target_path}")
        return
    result_frame = process_frame(None, target_frame)
    cv2.imwrite(output_path, result_frame)
    print(f"{NAME}: Enhanced image saved to {output_path}")


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    """Processes video frames using the frame processor core."""
    # source_path might be optional depending on how process_video is called
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)

# Replace existing play_in_terminal with region-aware version
def play_in_terminal(
    video_path_or_cam_idx,
    black2white_chars: List[str],
    black2white_ansi_colors: List[int],
    height: int,
    width: int,
    mode: PlayMode,
    max_fps: int = None,
    stop_event: threading.Event = None
):
    cap = cv2.VideoCapture(video_path_or_cam_idx)
    if not cap.isOpened():
        print("Cannot open capture device/file")
        return

    if max_fps is None:
        max_fps = cap.get(cv2.CAP_PROP_FPS)
        if max_fps <= 0:
            max_fps = 30

    frame_period_ns = 1e9 / max_fps
    prev_frame_time_ns = time.time_ns()

    # Prepare face detector once
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # Choose ramps: default passed in; pick two others from RAMP_SETS if available
    default_chars = black2white_chars
    default_colors = black2white_ansi_colors
    # use more contrasting ramps for eyes and mouth
    eyes_chars = RAMP_SETS[1] if len(RAMP_SETS) > 1 else default_chars
    mouth_chars = RAMP_SETS[3] if len(RAMP_SETS) > 3 else (RAMP_SETS[2] if len(RAMP_SETS) > 2 else default_chars)
    eyes_colors = default_colors
    mouth_colors = default_colors

    while True:
        if stop_event and stop_event.is_set():
            break

        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame. Ending playback.")
            break

        current_time_ns = time.time_ns()
        elapsed_time_ns = current_time_ns - prev_frame_time_ns

        # Frame timing control
        if elapsed_time_ns < frame_period_ns:
            if mode == PlayMode.VIDEO:
                time.sleep((frame_period_ns - elapsed_time_ns) / 1e9)
            elif mode == PlayMode.REALTIME:
                continue
            else:
                raise ValueError(f"Unhandled play mode: {mode}")

        prev_frame_time_ns = time.time_ns()

        # Full-res grayscale for detection, but we will resize for ASCII rendering
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        try:
            faces = face_cascade.detectMultiScale(
                gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
        except Exception:
            faces = []

        # Resize frame to terminal ascii size
        resized = cv2.resize(gray_full, (width, height), interpolation=cv2.INTER_NEAREST)

        # Prepare masks (same size as resized)
        eyes_mask = np.zeros_like(resized, dtype=np.uint8)
        mouth_mask = np.zeros_like(resized, dtype=np.uint8)

        if len(faces) > 0:
            fh_full, fw_full = gray_full.shape[:2]
            ry = height / fh_full
            rx = width / fw_full

            for (x, y, w_f, h_f) in faces:
                # widened / tuned regions to improve coverage
                ex1 = int(x + 0.08 * w_f)
                ey1 = int(y + 0.08 * h_f)
                ex2 = int(x + 0.92 * w_f)
                ey2 = int(y + 0.50 * h_f)

                mx1 = int(x + 0.10 * w_f)
                my1 = int(y + 0.50 * h_f)
                mx2 = int(x + 0.90 * w_f)
                my2 = int(y + 0.95 * h_f)

                # scale to resized coordinates
                r_ex1 = max(0, int(ex1 * rx))
                r_ey1 = max(0, int(ey1 * ry))
                r_ex2 = min(width, int(ex2 * rx))
                r_ey2 = min(height, int(ey2 * ry))

                r_mx1 = max(0, int(mx1 * rx))
                r_my1 = max(0, int(my1 * ry))
                r_mx2 = min(width, int(mx2 * rx))
                r_my2 = min(height, int(my2 * ry))

                if r_ex2 > r_ex1 and r_ey2 > r_ey1:
                    eyes_mask[r_ey1:r_ey2, r_ex1:r_ex2] = 255
                if r_mx2 > r_mx1 and r_my2 > r_my1:
                    mouth_mask[r_my1:r_my2, r_mx1:r_mx2] = 255

            # Soften masks for nicer blending (keep kernels small for small terminal sizes)
            k_eyes = 7 if min(eyes_mask.shape) > 7 else 3
            k_mouth = 9 if min(mouth_mask.shape) > 9 else 5
            eyes_mask = cv2.GaussianBlur(eyes_mask, (k_eyes, k_eyes), 3)
            mouth_mask = cv2.GaussianBlur(mouth_mask, (k_mouth, k_mouth), 5)

        try:
            ascii_frame = frame2ascii_regions(
                resized,
                default_chars,
                eyes_chars,
                mouth_chars,
                default_colors,
                eyes_colors,
                mouth_colors,
                eyes_mask,
                mouth_mask,
                threshold=5  # lower threshold to catch blurred masks
            )
        except Exception:
            # Fallback to whole-frame ascii on any error
            ascii_frame = frame2ascii(resized, default_chars, default_colors)

        print_video_frame_ascii(ascii_frame)

    cap.release()
    clear_console()
    print("Playback stopped.")

# --- END OF FILE face_enhancer.py ---
if __name__ == "__main__":
    root = tk.Tk()
    app = AsciiCamGUI(root)

    def on_closing():
        if app.running:
            app.stop()
            time.sleep(0.4)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()