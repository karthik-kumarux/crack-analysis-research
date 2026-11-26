"""Exploratory detector integration. Adapted from Notebook 06 cells 67, 86, 92–96.
No field validation or calibrated acceptance guarantee.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
from threadpoolctl import threadpool_limits
from .features import build_width_inputs

TILE_WIDTH = 640
OVERLAP = 128
STRIDE = TILE_WIDTH - OVERLAP
GLOBAL_NMS_IOU = 0.50
PATCH_MARGIN = 60
MIN_JUNCTION_DISTANCE = 30
MIN_ENDPOINT_DISTANCE = 30
MAX_ANGLE_DEVIATION = 15
MIN_ANISOTROPY = 4
G1_RADII = [10, 20, 30]
MIN_GLOBAL_SPACING = 100

def box_iou(box, others):

    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])

    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])

    intersection = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    area1 = (
        (box[2] - box[0]) *
        (box[3] - box[1])
    )

    area2 = (
        (others[:, 2] - others[:, 0]) *
        (others[:, 3] - others[:, 1])
    )

    union = area1 + area2 - intersection

    return intersection / np.maximum(union, 1e-9)

def angular_difference(a, b):

    return np.degrees(
        np.arccos(
            np.clip(abs(np.dot(a, b)), 0, 1)
        )
    )

def get_local_tangent(points, local_tree, point, radius):

    indices = local_tree.query_ball_point(
        point, radius
    )

    if len(indices) < 5:
        return None, 0.0

    neighbours = points[indices]

    values, vectors = np.linalg.eigh(
        np.cov(neighbours.T)
    )

    anisotropy = (
        values[-1] / max(values[0], 1e-9)
    )

    return vectors[:, -1], anisotropy

def reconstruct_profile(region, first_row, endpoints):

    endpoints = np.asarray(endpoints, dtype=float)

    xs = np.linspace(
        endpoints[0, 0], endpoints[1, 0], 501
    )

    ys = np.linspace(
        endpoints[0, 1], endpoints[1, 1], 501
    )

    # Crop horizontally to minimize memory usage
    left = max(0, int(np.floor(xs.min())) - 3)

    right = min(
        region.shape[1],
        int(np.ceil(xs.max())) + 4
    )

    crop = region[:, left:right, :].astype(float)

    coords = np.vstack([
        ys - 0.5 - first_row,
        xs - 0.5 - left
    ])

    rgb = np.column_stack([
        map_coordinates(
            crop[:, :, channel],
            coords,
            order=0,
            mode="nearest"
        )
        for channel in range(3)
    ])

    return np.round(rgb.mean(axis=1), 2)

def tile_detect(region_rgb, row_start, detector):
    if region_rgb.ndim != 3 or region_rgb.shape[2] != 3 or region_rgb.shape[1] < TILE_WIDTH:
        raise ValueError("Expected RGB strip at least 640 pixels wide")
    strip_height, strip_width = region_rgb.shape[:2]

    tile_starts = list(range(
        0,
        strip_width - TILE_WIDTH + 1,
        STRIDE
    ))

    last_start = strip_width - TILE_WIDTH

    if tile_starts[-1] != last_start:
        tile_starts.append(last_start)

    print("Source strip:", region_rgb.shape)
    print("Total tiles:", len(tile_starts))

    detection_records = []
    tile_records = []

    for tile_id, start_x in enumerate(tile_starts, 1):

        end_x = start_x + TILE_WIDTH

        tile_rgb = region_rgb[
            :, start_x:end_x, :
        ]

        # Ultralytics NumPy image input uses BGR
        tile_bgr = np.ascontiguousarray(
            tile_rgb[:, :, ::-1]
        )

        result = detector.predict(
            source=tile_bgr,
            imgsz=640,
            conf=0.25,
            iou=0.50,
            device="cpu",
            verbose=False
        )[0]

        boxes = result.boxes

        count = len(boxes)

        tile_records.append({
            "Tile_ID": tile_id,
            "Start_X": start_x,
            "End_X": end_x,
            "Detections": count
        })

        if count > 0:

            coordinates = boxes.xyxy.cpu().numpy()
            confidence = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy()

            for xyxy, score, cls in zip(
                coordinates, confidence, classes
            ):

                x_min, y_min, x_max, y_max = xyxy

                detection_records.append({
                    "Tile_ID": tile_id,
                    "Class": detector.names[int(cls)],
                    "Confidence": float(score),

                    "X1": float(x_min + start_x),
                    "Y1": float(y_min + row_start),

                    "X2": float(x_max + start_x),
                    "Y2": float(y_max + row_start)
                })

        print(
            f"Tile {tile_id}/{len(tile_starts)}"
            f" | Detections: {count}",
            flush=True
        )

    tile_summary = pd.DataFrame(tile_records)

    strip_detections = pd.DataFrame(
        detection_records,
        columns=[
            "Tile_ID", "Class", "Confidence",
            "X1", "Y1", "X2", "Y2"
        ]
    )
    return strip_detections, tile_summary

def global_nms(strip_detections):
    ranked = strip_detections.sort_values(
        "Confidence",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    boxes = ranked[
        ["X1", "Y1", "X2", "Y2"]
    ].to_numpy()

    remaining = np.arange(len(ranked))

    keep = []

    while len(remaining) > 0:

        current = remaining[0]

        keep.append(current)

        remaining = remaining[1:]

        if len(remaining) == 0:
            break

        overlaps = box_iou(
            boxes[current],
            boxes[remaining]
        )

        remaining = remaining[
            overlaps <= GLOBAL_NMS_IOU
        ]


    merged_detections = ranked.iloc[
        keep
    ].reset_index(drop=True)

    merged_detections.insert(
        0,
        "Detection_ID",
        np.arange(1, len(merged_detections) + 1)
    )

    merged_detections["Box_Width"] = (
        merged_detections["X2"] -
        merged_detections["X1"]
    )

    merged_detections["Box_Height"] = (
        merged_detections["Y2"] -
        merged_detections["Y1"]
    )

    merged_detections["Tile_Width_Fraction"] = (
        merged_detections["Box_Width"] / TILE_WIDTH
    )
    return merged_detections

def segment_patch(rgb, left, top, detection_box, detection_id):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB patch")
    bx1, by1, bx2, by2 = map(int, detection_box)
    if not (0 <= bx1-left < bx2-left <= rgb.shape[1] and 0 <= by1-top < by2-top <= rgb.shape[0]):
        raise ValueError("Box outside patch")
    det_id = detection_id
    detector_component_records = []
    gray = rgb.astype(float).mean(axis=2)

    smoothed = ndi.gaussian_filter(
        gray, sigma=1.5
    )

    background = ndi.gaussian_filter(
        gray, sigma=20
    )

    response = background - smoothed

    positive = response[response > 0]

    threshold = (
        max(8.0, float(threshold_otsu(positive)))
        if positive.size > 0 else np.inf
    )

    mask = response >= threshold

    mask = ndi.binary_closing(
        mask,
        structure=np.ones((3, 3), dtype=bool)
    )

    labels_det, count = ndi.label(mask)

    sizes = np.bincount(labels_det.ravel())

    objects = ndi.find_objects(labels_det)

    skeleton_labels = np.zeros(
        labels_det.shape,
        dtype=np.int32
    )

    eligible_labels = []

    # Detection box within the local patch
    box_labels = labels_det[
        by1 - top:by2 - top,
        bx1 - left:bx2 - left
    ]

    for label_id, slices in enumerate(objects, 1):

        if slices is None:
            continue

        area = int(sizes[label_id])

        if area < 60:
            continue

        y_slice, x_slice = slices

        extent = max(
            y_slice.stop - y_slice.start - 1,
            x_slice.stop - x_slice.start - 1
        )

        if extent < 80:
            continue

        overlap = np.count_nonzero(
            box_labels == label_id
        )

        if overlap == 0:
            continue

        component = labels_det == label_id

        skeleton = skeletonize(component)

        skeleton_count = int(skeleton.sum())

        if skeleton_count == 0:
            continue

        skeleton_labels[skeleton] = label_id

        eligible_labels.append(label_id)

        detector_component_records.append({
            "Detection_ID": det_id,
            "Component_ID": label_id,
            "Area_px": area,
            "Extent_px": extent,
            "Pixels_Inside_Box": overlap,
            "Skeleton_Pixels": skeleton_count
        })
    region = {"RGB":rgb,"Labels":labels_det,"Skeleton_Labels":skeleton_labels,"Eligible_Labels":eligible_labels,"Left":left,"Top":top,"Detection_Box":[bx1,by1,bx2,by2]}
    return region, detector_component_records, dict(Threshold=threshold,Connected_Components=count,Eligible_Components=len(eligible_labels),Skeleton_Pixels=int(np.count_nonzero(skeleton_labels)))

def screen_geometry(detector_regions, merged_detections, row_start, strip_height, strip_width):
    integrated_candidates = []
    for det_id, region in detector_regions.items():

        left = region["Left"]
        top = region["Top"]

        bx1, by1, bx2, by2 = region["Detection_Box"]

        confidence = float(
            merged_detections.loc[
                merged_detections["Detection_ID"] == det_id,
                "Confidence"
            ].iloc[0]
        )

        region_records = []

        for component_id in region["Eligible_Labels"]:

            skeleton = (
                region["Skeleton_Labels"] == component_id
            )

            yy, xx = np.where(skeleton)

            points = np.column_stack([
                xx, yy
            ]).astype(float)

            local_tree = cKDTree(points)

            # Identify skeleton topology
            local_degree = ndi.convolve(
                skeleton.astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8),
                mode="constant",
                cval=0
            ) - skeleton.astype(np.uint8)

            jy, jx = np.where(
                skeleton & (local_degree >= 3)
            )

            ey, ex = np.where(
                skeleton & (local_degree == 1)
            )

            junctions = np.column_stack([jx, jy])
            endpoints = np.column_stack([ex, ey])

            junction_distances = (
                cKDTree(junctions).query(points)[0]
                if len(junctions)
                else np.full(len(points), np.inf)
            )

            endpoint_distances = (
                cKDTree(endpoints).query(points)[0]
                if len(endpoints)
                else np.full(len(points), np.inf)
            )

            for i, point in enumerate(points):

                px, py = point.astype(int)

                center = point + np.array([left, top])

                junction_distance = junction_distances[i]
                endpoint_distance = endpoint_distances[i]

                reasons = []

                if local_degree[py, px] != 2:
                    reasons.append("Invalid topology")

                if junction_distance < MIN_JUNCTION_DISTANCE:
                    reasons.append("Near junction")

                if endpoint_distance < MIN_ENDPOINT_DISTANCE:
                    reasons.append("Near endpoint")

                # Restrict measurement centres to detection box
                if not (
                    bx1 <= center[0] + 0.5 < bx2
                    and by1 <= center[1] + 0.5 < by2
                ):
                    reasons.append("Outside detection box")

                directions = [
                    get_local_tangent(
                        points, local_tree, point, radius
                    )
                    for radius in G1_RADII
                ]

                if any(t is None for t, _ in directions):

                    max_angle = np.inf
                    anisotropy = 0.0

                    start = np.full(2, np.nan)
                    end = np.full(2, np.nan)

                    reasons.append("Insufficient neighbours")

                else:

                    t10 = directions[0][0]
                    t20 = directions[1][0]
                    t30, anisotropy = directions[2]

                    max_angle = max(
                        angular_difference(t10, t30),
                        angular_difference(t20, t30)
                    )

                    if max_angle > MAX_ANGLE_DEVIATION:
                        reasons.append("Unstable direction")

                    if anisotropy < MIN_ANISOTROPY:
                        reasons.append("Low anisotropy")

                    normal = np.array([
                        -t30[1], t30[0]
                    ])

                    # Consistent profile orientation
                    if (
                        normal[1] < 0
                        or (
                            normal[1] == 0
                            and normal[0] < 0
                        )
                    ):
                        normal = -normal

                    start = center - 250 * normal
                    end = center + 250 * normal

                    # Validate against full available strip,
                    # not just the segmentation crop
                    bounds_valid = (
                        min(start[0], end[0]) >= 0
                        and max(start[0], end[0])
                        <= strip_width - 1
                        and min(start[1], end[1]) >= row_start
                        and max(start[1], end[1])
                        <= row_start + strip_height - 1
                    )

                    if not bounds_valid:
                        reasons.append("Invalid bounds")

                record = {
                    "Detection_ID": det_id,
                    "Component_ID": component_id,
                    "Detection_Confidence": confidence,

                    "Center_X": center[0],
                    "Center_Y": center[1],

                    "X1": start[0],
                    "Y1": start[1],
                    "X2": end[0],
                    "Y2": end[1],

                    "Junction_Distance_px": junction_distance,
                    "Endpoint_Distance_px": endpoint_distance,

                    "Max_Angle_Deviation_deg": max_angle,
                    "PCA_Anisotropy": anisotropy,

                    "Geometry_Passed": len(reasons) == 0,

                    "Rejection_Reasons": (
                        "; ".join(reasons)
                        if reasons else "None"
                    )
                }

                region_records.append(record)

        integrated_candidates.extend(region_records)

        passed_count = sum(
            r["Geometry_Passed"]
            for r in region_records
        )

        print(
            f"Detection {det_id} | "
            f"Candidates: {len(region_records)} | "
            f"Passed: {passed_count}",
            flush=True
        )


    integrated_geometry = pd.DataFrame(
        integrated_candidates
    )
    if integrated_geometry.empty:
        integrated_geometry = pd.DataFrame(columns=["Detection_ID","Component_ID","Detection_Confidence","Center_X","Center_Y","X1","Y1","X2","Y2","Junction_Distance_px","Endpoint_Distance_px","Max_Angle_Deviation_deg","PCA_Anisotropy","Geometry_Passed","Rejection_Reasons"])
    return integrated_geometry

def select_rois(integrated_geometry):
    integrated_passed = integrated_geometry[integrated_geometry["Geometry_Passed"].astype(bool)].copy()
    ranked_candidates = integrated_passed.sort_values(
        [
            "Max_Angle_Deviation_deg",
            "PCA_Anisotropy",
            "Detection_Confidence"
        ],
        ascending=[True, False, False],
        kind="stable"
    )

    selected_records = []
    global_centers = []

    for _, candidate in ranked_candidates.iterrows():

        center = candidate[
            ["Center_X", "Center_Y"]
        ].to_numpy(dtype=float)

        if any(
            np.linalg.norm(center - previous)
            < MIN_GLOBAL_SPACING
            for previous in global_centers
        ):
            continue

        global_centers.append(center)
        selected_records.append(candidate)


    integrated_rois = pd.DataFrame(
        selected_records,
        columns=integrated_geometry.columns
    )
    return integrated_rois

def predict_profiles(profiles, width_model, risk_model):
    """Single-profile inference, matching notebook cell 96 (not bulk feature layout)."""
    profiles = np.asarray(profiles, dtype=float)
    if profiles.ndim != 2 or profiles.shape[1] != 501 or not np.isfinite(profiles).all():
        raise ValueError("Invalid profile matrix")
    widths, risks = [], []
    with threadpool_limits(limits=2):
        for profile in profiles:
            features = build_width_inputs(profile.reshape(1,-1))
            width = max(width_model.predict(features)[0], 0)
            risk = risk_model.predict_proba(np.column_stack([[width], features]))[0,1]
            widths.append(width); risks.append(risk)
    return np.asarray(widths), np.asarray(risks)

def segment_strip(region_rgb, row_start, merged_detections):
    strip_height, strip_width = region_rgb.shape[:2]
    regions = {}; components = []; summaries = []
    for _, detection in merged_detections.iterrows():
        det_id = int(detection["Detection_ID"])

        # Bounding box in global image coordinates
        bx1 = max(0, int(np.floor(detection["X1"])))
        bx2 = min(strip_width, int(np.ceil(detection["X2"])))

        by1 = max(row_start, int(np.floor(detection["Y1"])))

        by2 = min(
            row_start + strip_height,
            int(np.ceil(detection["Y2"]))
        )

        # Add surrounding context
        left = max(0, bx1 - PATCH_MARGIN)
        right = min(strip_width, bx2 + PATCH_MARGIN)

        top = max(row_start, by1 - PATCH_MARGIN)

        bottom = min(
            row_start + strip_height,
            by2 + PATCH_MARGIN
        )

        rgb = region_rgb[
            top - row_start:bottom - row_start,
            left:right
        ].copy()
        region, records, summary = segment_patch(rgb,left,top,[bx1,by1,bx2,by2],det_id)
        regions[det_id] = region; components.extend(records)
        summaries.append(dict(Detection_ID=det_id,Confidence=detection['Confidence'],Patch_Width=rgb.shape[1],Patch_Height=rgb.shape[0],**summary))
    return regions, pd.DataFrame(components), pd.DataFrame(summaries)

def sample_selected_rois(region_rgb, row_start, rois):
    profiles = []
    for _, roi in rois.iterrows():
        points=np.array([[roi.X1,roi.Y1],[roi.X2,roi.Y2]],dtype=float)
        if not np.isclose(np.linalg.norm(points[1]-points[0]),500,atol=1e-6,rtol=0):
            raise ValueError('Invalid line length')
        profiles.append(reconstruct_profile(region_rgb,row_start,points+0.5))
    return np.asarray(profiles,dtype=float).reshape(-1,501)
