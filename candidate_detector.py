import csv
import cv2
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

import config


class CandidateDetector:
    """
    Monitors object detections and tracking states to identify frames
    with potential errors (false negatives, track loss, low confidence).
    
    Includes Production-Grade Filtering:
    1. Visual Deduplication via Perceptual Hashing (dHash)
    2. Image Quality Gates (Blur & Brightness verification)
    3. Global Time-based Rate-Limiting & Run Quota
    """

    def __init__(
        self,
        run_candidates_dir: Optional[Path] = None,
        model_name: str = "yolov8n.pt",
        semantic_version: str = "v1.0.0",
        model_artifact: str = "yolov8n.pt",
        low_conf_range: tuple = (config.LOW_CONF_MIN, config.LOW_CONF_MAX),
        track_loss_min_frames: int = config.TRACK_LOSS_MIN_FRAMES,
        cooldown_frames: int = config.SNAPSHOT_COOLDOWN_FRAMES,
        border_margin: int = config.BORDER_MARGIN_PIXELS,
        max_candidates: int = config.MAX_CANDIDATES_PER_RUN,
        global_cooldown: int = config.GLOBAL_COOLDOWN_FRAMES,
        min_blur_score: float = config.MIN_BLUR_SCORE,
        min_brightness: float = config.MIN_BRIGHTNESS,
        max_brightness: float = config.MAX_BRIGHTNESS,
        hash_max_diff: int = config.HASH_SIMILARITY_MAX_DIFF,
    ):
        self.candidates_dir = Path(run_candidates_dir or config.CANDIDATES_DIR)
        self.img_dir = self.candidates_dir / "images"
        self.preview_dir = self.candidates_dir / "previews"
        self.meta_dir = self.candidates_dir / "metadata"

        # Model provenance metadata
        self.model_name = model_name
        self.semantic_version = semantic_version
        self.model_artifact = model_artifact

        # Ensure output directories exist
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        self.low_conf_min, self.low_conf_max = low_conf_range
        self.track_loss_min_frames = track_loss_min_frames
        self.cooldown_frames = cooldown_frames
        self.border_margin = border_margin

        # Rate Limiting & Quotas
        self.max_candidates = max_candidates
        self.global_cooldown = global_cooldown
        self.last_global_snapshot_frame: Dict[str, int] = {}

        # Quality Gate Parameters (from check.md)
        self.min_blur_score = min_blur_score
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

        # Perceptual Hashing (dHash) for Visual Deduplication
        self.hash_max_diff = hash_max_diff
        self.captured_hashes: List[int] = []

        # Tracking state cache: tracker_id -> dict
        self.active_tracks: Dict[int, Dict[str, Any]] = {}
        # Pending track-loss buffer to avoid false alarms on temporary 1-2 frame dips
        # {tracker_id: {"candidate_frame": frame, "frame_idx": int, "details": dict, "highlight_bbox": bbox, "missing_since": int}}
        self.pending_track_losses: Dict[int, Dict[str, Any]] = {}
        self.track_loss_persistence_frames = 3  # Must be missing for at least 3 consecutive frames
        # Cooldown registry for individual tracker IDs
        self.cooldown_registry: Dict[str, int] = {}

        # Statistics & Metrics
        self.total_candidates_saved = 0
        self.stats_by_reason: Counter = Counter()
        self.stats_by_class: Counter = Counter()

        # Suppression counters
        self.filtered_duplicates_count = 0
        self.filtered_blurry_count = 0
        self.filtered_brightness_count = 0
        self.filtered_quota_reached = False

        # Previous frame buffer for exit snapshot capture
        self.prev_frame: Optional[np.ndarray] = None

    @staticmethod
    def compute_dhash(crop: np.ndarray, hash_size: int = 8) -> int:
        """
        Compute 64-bit difference hash (dHash) on vehicle crop
        for ultrafast visual similarity comparison.
        """
        if crop is None or crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        diff = resized[:, 1:] > resized[:, :-1]
        return sum([2 ** i for i, v in enumerate(diff.flatten()) if v])

    def is_visual_duplicate(self, crop: np.ndarray) -> bool:
        """
        Check if image crop is visually similar to any previously captured candidate.
        Uses Hamming distance on 64-bit perceptual dHash.
        """
        new_hash = self.compute_dhash(crop)
        if new_hash == 0:
            return False

        for existing_hash in self.captured_hashes:
            # bit_count() calculates Hamming distance in O(1)
            dist = (new_hash ^ existing_hash).bit_count()
            if dist <= self.hash_max_diff:
                return True
        return False

    def validate_quality(self, frame: np.ndarray) -> Tuple[bool, str]:
        """
        Quality Gate: Discard blurry or extreme brightness frames (Quality Gate from check.md).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        # 1. Blur test (Laplacian variance)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < self.min_blur_score:
            return False, "blurry"

        # 2. Brightness test (Mean pixel intensity: 35-225)
        brightness = float(np.mean(gray))
        if not (self.min_brightness <= brightness <= self.max_brightness):
            return False, "extreme_brightness"

        return True, "ok"

    def is_near_border(self, bbox: np.ndarray, frame_shape: tuple) -> bool:
        """Check if bounding box [x1, y1, x2, y2] is near frame borders (natural exit)."""
        height, width = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        return (
            x1 <= self.border_margin
            or y1 <= self.border_margin
            or x2 >= (width - self.border_margin)
            or y2 >= (height - self.border_margin)
        )

    def should_capture_object(self, key: str, current_frame_idx: int) -> bool:
        """Debounce capture events for the same specific object tracker."""
        last_frame = self.cooldown_registry.get(key, -999999)
        if current_frame_idx - last_frame >= self.cooldown_frames:
            self.cooldown_registry[key] = current_frame_idx
            return True
        return False

    def save_candidate(
        self,
        frame: np.ndarray,
        frame_idx: int,
        reason: str,
        details: Dict[str, Any],
        highlight_bbox: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """
        Save raw frame, annotated preview, and metadata JSON after passing all filters.
        """
        # Quota check
        if self.total_candidates_saved >= self.max_candidates:
            if not self.filtered_quota_reached:
                print(f"🛑 [Quota Reached] Maximum {self.max_candidates} diverse candidates captured for this run.")
                self.filtered_quota_reached = True
            return None

        # Global rate-limiting per reason
        last_global = self.last_global_snapshot_frame.get(reason, -999999)
        if frame_idx - last_global < self.global_cooldown:
            return None

        # Image Quality Gate check
        quality_ok, quality_err = self.validate_quality(frame)
        if not quality_ok:
            if quality_err == "blurry":
                self.filtered_blurry_count += 1
            else:
                self.filtered_brightness_count += 1
            return None

        # Visual Deduplication check (dHash on vehicle crop)
        h, w = frame.shape[:2]
        if highlight_bbox is not None:
            x1, y1, x2, y2 = map(int, highlight_bbox)
            crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        else:
            crop = frame

        if self.is_visual_duplicate(crop):
            self.filtered_duplicates_count += 1
            return None

        # Register hash and update global cooldown
        new_hash = self.compute_dhash(crop)
        if new_hash != 0:
            self.captured_hashes.append(new_hash)
        self.last_global_snapshot_frame[reason] = frame_idx

        # Generate unique candidate file
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        candidate_id = f"cand_{timestamp}_f{frame_idx:06d}_{reason}"

        img_path = self.img_dir / f"{candidate_id}.jpg"
        preview_path = self.preview_dir / f"{candidate_id}.jpg"
        meta_path = self.meta_dir / f"{candidate_id}.json"

        # 1. Save clean original frame (for CVAT annotation)
        cv2.imwrite(str(img_path), frame)

        # 2. Save annotated preview for UI review
        preview = frame.copy()
        if highlight_bbox is not None:
            x1, y1, x2, y2 = map(int, highlight_bbox)
            if reason == "track_loss":
                color = (0, 0, 255)  # Red
            elif reason == "uncounted_exit":
                color = (255, 0, 255)  # Magenta / Fuchsia
            else:
                color = (0, 165, 255)  # Orange for low_confidence

            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 3)
            conf_val = details.get("confidence", details.get("last_confidence", 0.0))
            label = f"[{reason}] {details.get('class_name', '')} {conf_val:.2f}"
            cv2.putText(
                preview,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        banner_text = f"[{self.semantic_version}] Alert: {reason.upper()} (Frame {frame_idx})"
        cv2.putText(
            preview,
            banner_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(preview_path), preview)

        # 3. Save metadata JSON
        metadata = {
            "candidate_id": candidate_id,
            "frame_idx": frame_idx,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_version": self.semantic_version,
            "model_artifact": self.model_artifact,
            "model_weights": self.model_name,
            "reason": reason,
            "details": details,
            "image_file": f"images/{candidate_id}.jpg",
            "preview_file": f"previews/{candidate_id}.jpg",
            "reviewed": False,
            "status": "pending",
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        self.total_candidates_saved += 1
        self.stats_by_reason[reason] += 1
        class_name = details.get("class_name", "unknown")
        self.stats_by_class[class_name] += 1

        print(
            f"✨ [Diverse Candidate Captured] #{self.total_candidates_saved} | ID: {candidate_id} | Class: {class_name} | Reason: {reason}"
        )
        return candidate_id

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        detections: Any,
        model_names: Dict[int, str],
        counted_ids: Optional[set] = None,
        line_y: Optional[int] = None,
    ):
        """
        Analyze current frame detections & tracker states with quality and duplicate filtering.
        """
        if self.total_candidates_saved >= self.max_candidates:
            self.prev_frame = frame.copy()
            return

        current_tracked_ids = set()

        if detections is not None and len(detections) > 0 and detections.tracker_id is not None:
            for bbox, conf, class_id, tracker_id in zip(
                detections.xyxy,
                detections.confidence,
                detections.class_id,
                detections.tracker_id,
            ):
                current_tracked_ids.add(tracker_id)
                class_name = model_names.get(int(class_id), f"class_{class_id}")

                # Update track history
                if tracker_id not in self.active_tracks:
                    tinfo = {
                        "first_frame": frame_idx,
                        "last_frame": frame_idx,
                        "first_bbox": bbox.copy(),
                        "last_bbox": bbox.copy(),
                        "frame_count": 1,
                        "class_name": class_name,
                        "confidence": float(conf),
                        "line_crossing_frame": None,
                        "line_crossing_frame_idx": None,
                        "line_crossing_bbox": None,
                        "line_crossing_conf": None,
                        "min_dist_to_line": float("inf"),
                        "pre_exit_frame": None,
                        "pre_exit_frame_idx": None,
                        "pre_exit_bbox": None,
                        "pre_exit_conf": None,
                    }
                    self.active_tracks[tracker_id] = tinfo
                else:
                    tinfo = self.active_tracks[tracker_id]
                    tinfo["last_frame"] = frame_idx
                    tinfo["frame_count"] += 1
                    tinfo["last_bbox"] = bbox.copy()
                    tinfo["confidence"] = float(conf)

                # Track golden frames for uncounted_exit
                h_frame = frame.shape[0]
                y_center = (bbox[1] + bbox[3]) / 2.0

                # Golden Frame 1: Closest to counting line (at line crossing)
                if line_y is not None:
                    dist_line = abs(y_center - line_y)
                    if dist_line < tinfo.get("min_dist_to_line", float("inf")):
                        tinfo["min_dist_to_line"] = dist_line
                        tinfo["line_crossing_frame"] = frame.copy()
                        tinfo["line_crossing_frame_idx"] = frame_idx
                        tinfo["line_crossing_bbox"] = bbox.copy()
                        tinfo["line_crossing_conf"] = float(conf)

                # Golden Frame 2: Pre-exit (closest to camera, largest resolution, but before bottom border cut)
                if bbox[3] <= (h_frame - max(self.border_margin + 20, 55)):
                    tinfo["pre_exit_frame"] = frame.copy()
                    tinfo["pre_exit_frame_idx"] = frame_idx
                    tinfo["pre_exit_bbox"] = bbox.copy()
                    tinfo["pre_exit_conf"] = float(conf)

                # 1. CHECK LOW CONFIDENCE (Uncertainty Sampling)
                if self.low_conf_min <= conf <= self.low_conf_max:
                    cooldown_key = f"lowconf_id_{tracker_id}"
                    if self.should_capture_object(cooldown_key, frame_idx):
                        details = {
                            "tracker_id": int(tracker_id),
                            "class_name": class_name,
                            "confidence": float(conf),
                            "bbox": [float(c) for c in bbox],
                        }
                        self.save_candidate(
                            frame=frame,
                            frame_idx=frame_idx,
                            reason="low_confidence",
                            details=details,
                            highlight_bbox=bbox,
                        )

        # 2. CHECK DISAPPEARED TRACKS (Uncounted Bottom Exit or Track Loss)
        height, width = frame.shape[:2]
        for tid, tinfo in self.active_tracks.items():
            if tid not in current_tracked_ids and tinfo["last_frame"] == frame_idx - 1:
                frame_count = tinfo["frame_count"]
                last_bbox = tinfo["last_bbox"]
                first_bbox = tinfo.get("first_bbox", last_bbox)

                # A. CHECK UNCOUNTED BOTTOM EXIT
                # Vehicle exited near bottom border (y2 >= height - margin) without ever being counted
                is_near_bottom = last_bbox[3] >= (height - max(self.border_margin, 45))
                moved_downward = (last_bbox[3] - first_bbox[3]) > 10
                is_uncounted = (counted_ids is not None and int(tid) not in counted_ids)
                # Ensure vehicle actually entered/spawned before the counting line (not created below line)
                spawned_above_line = (line_y is None or first_bbox[1] < line_y)

                # Check if this track is a duplicate phantom overlapping with ANY counted track
                is_duplicate_of_counted = False
                if counted_ids:
                    for other_tid, other_tinfo in self.active_tracks.items():
                        if other_tid != tid and int(other_tid) in counted_ids:
                            ob = other_tinfo["last_bbox"]
                            ix1 = max(last_bbox[0], ob[0])
                            iy1 = max(last_bbox[1], ob[1])
                            ix2 = min(last_bbox[2], ob[2])
                            iy2 = min(last_bbox[3], ob[3])
                            iw = max(0.0, ix2 - ix1)
                            ih = max(0.0, iy2 - iy1)
                            inter = iw * ih
                            if inter > 0:
                                area_a = (last_bbox[2] - last_bbox[0]) * (last_bbox[3] - last_bbox[1])
                                area_b = (ob[2] - ob[0]) * (ob[3] - ob[1])
                                min_area = min(area_a, area_b)
                                if min_area > 0 and (inter / min_area) >= 0.40:
                                    is_duplicate_of_counted = True
                                    break

                if (
                    is_uncounted
                    and is_near_bottom
                    and moved_downward
                    and spawned_above_line
                    and not is_duplicate_of_counted
                    and frame_count >= self.track_loss_min_frames
                ):
                    cooldown_key = f"uncounted_exit_id_{tid}"
                    if self.should_capture_object(cooldown_key, tinfo["last_frame"]):
                        # 1. Snapshot Time 1: Line Crossing Frame (at counting line, 100% unclipped)
                        if tinfo.get("line_crossing_frame") is not None:
                            details_line = {
                                "tracker_id": int(tid),
                                "class_name": tinfo["class_name"],
                                "tracked_duration_frames": frame_count,
                                "first_bbox": [float(c) for c in first_bbox],
                                "last_known_bbox": [float(c) for c in tinfo["line_crossing_bbox"]],
                                "last_confidence": tinfo["line_crossing_conf"],
                                "stage": "line_crossing",
                                "exit_edge": "bottom",
                                "uncounted": True,
                            }
                            self.save_candidate(
                                frame=tinfo["line_crossing_frame"],
                                frame_idx=tinfo["line_crossing_frame_idx"],
                                reason="uncounted_exit",
                                details=details_line,
                                highlight_bbox=tinfo["line_crossing_bbox"],
                            )

                        # 2. Snapshot Time 2: Pre-Exit Frame (largest resolution before touching bottom)
                        pre_frame = tinfo.get("pre_exit_frame")
                        pre_idx = tinfo.get("pre_exit_frame_idx")
                        pre_bbox = tinfo.get("pre_exit_bbox")
                        pre_conf = tinfo.get("pre_exit_conf")

                        if pre_frame is not None and pre_idx != tinfo.get("line_crossing_frame_idx"):
                            details_pre = {
                                "tracker_id": int(tid),
                                "class_name": tinfo["class_name"],
                                "tracked_duration_frames": frame_count,
                                "first_bbox": [float(c) for c in first_bbox],
                                "last_known_bbox": [float(c) for c in pre_bbox],
                                "last_confidence": pre_conf,
                                "stage": "pre_exit",
                                "exit_edge": "bottom",
                                "uncounted": True,
                            }
                            self.save_candidate(
                                frame=pre_frame,
                                frame_idx=pre_idx,
                                reason="uncounted_exit",
                                details=details_pre,
                                highlight_bbox=pre_bbox,
                            )
                        elif tinfo.get("line_crossing_frame") is None:
                            # Fallback if neither pre-exit nor line snapshot captured
                            capture_frame = self.prev_frame if self.prev_frame is not None else frame
                            details_fallback = {
                                "tracker_id": int(tid),
                                "class_name": tinfo["class_name"],
                                "tracked_duration_frames": frame_count,
                                "first_bbox": [float(c) for c in first_bbox],
                                "last_known_bbox": [float(c) for c in last_bbox],
                                "last_confidence": tinfo["confidence"],
                                "stage": "exit_fallback",
                                "exit_edge": "bottom",
                                "uncounted": True,
                            }
                            self.save_candidate(
                                frame=capture_frame,
                                frame_idx=tinfo["last_frame"],
                                reason="uncounted_exit",
                                details=details_fallback,
                                highlight_bbox=last_bbox,
                            )

                # B. CHECK TRACK LOSS (False Negative Detection with Persistence Verification)
                elif frame_count >= self.track_loss_min_frames and not self.is_near_border(last_bbox, frame.shape):
                    if tid not in self.pending_track_losses:
                        details = {
                            "tracker_id": int(tid),
                            "class_name": tinfo["class_name"],
                            "tracked_duration_frames": frame_count,
                            "last_known_bbox": [float(c) for c in last_bbox],
                            "last_confidence": tinfo["confidence"],
                        }
                        self.pending_track_losses[tid] = {
                            "frame": frame.copy(),
                            "frame_idx": frame_idx,
                            "details": details,
                            "highlight_bbox": last_bbox,
                            "missing_since": frame_idx,
                        }

        # If a pending lost track reappears, cancel the false alarm!
        for tid in list(self.pending_track_losses.keys()):
            if tid in current_tracked_ids:
                del self.pending_track_losses[tid]

        # If a pending lost track remains missing for >= track_loss_persistence_frames, commit snapshot!
        for tid in list(self.pending_track_losses.keys()):
            p = self.pending_track_losses[tid]
            if frame_idx - p["missing_since"] >= self.track_loss_persistence_frames:
                cooldown_key = f"trackloss_id_{tid}"
                if self.should_capture_object(cooldown_key, p["frame_idx"]):
                    self.save_candidate(
                        frame=p["frame"],
                        frame_idx=p["frame_idx"],
                        reason="track_loss",
                        details=p["details"],
                        highlight_bbox=p["highlight_bbox"],
                    )
                del self.pending_track_losses[tid]

        # Cleanup tracks inactive for > 30 frames
        expired_ids = [
            tid
            for tid, tinfo in self.active_tracks.items()
            if frame_idx - tinfo["last_frame"] > 30
        ]
        for tid in expired_ids:
            del self.active_tracks[tid]
            if tid in self.pending_track_losses:
                del self.pending_track_losses[tid]

        # Keep clean copy of frame for exit snapshot
        self.prev_frame = frame.copy()

    def save_run_report(
        self,
        source: str,
        source_name: str,
        model_name: str,
        start_time_str: str,
        end_time_str: str,
        duration_seconds: float,
        total_frames: int,
        vehicles_in: int,
        vehicles_out: int,
        semantic_version: str = "v1.0.0",
    ) -> Dict[str, Any]:
        """
        Generate and save a detailed run report including deduplication & quality metrics.
        """
        clean_source_path = source if not source.startswith("rtsp://") else "rtsp://[camera_stream]"
        fps_avg = round(total_frames / duration_seconds, 2) if duration_seconds > 0 else 0

        report_data = {
            "run_id": self.candidates_dir.name,
            "source_name": source_name,
            "source_path": clean_source_path,
            "model_version": model_name,
            "semantic_version": getattr(self, "semantic_version", semantic_version),
            "model_artifact": getattr(self, "model_artifact", "yolov8n.pt"),
            "model_weights": model_name,
            "start_time": start_time_str,
            "end_time": end_time_str,
            "duration_seconds": round(duration_seconds, 2),
            "total_frames_processed": total_frames,
            "fps_average": fps_avg,
            "counting_summary": {
                "vehicles_in": vehicles_in,
                "vehicles_out": vehicles_out,
                "total_vehicles_counted": vehicles_in + vehicles_out,
            },
            "suspicious_snapshots_summary": {
                "total_captured": self.total_candidates_saved,
                "breakdown_by_reason": dict(self.stats_by_reason),
                "breakdown_by_class": dict(self.stats_by_class),
            },
            "filtering_intelligence": {
                "duplicates_suppressed_by_dhash": self.filtered_duplicates_count,
                "blurry_frames_rejected": self.filtered_blurry_count,
                "extreme_brightness_rejected": self.filtered_brightness_count,
                "max_quota_cap": self.max_candidates,
            },
            "candidates_directory": str(self.candidates_dir),
        }

        # 1. Save specific run_report.json inside this run's folder
        report_path = self.candidates_dir / "run_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        # 2. Update global reports/runs_history.json
        reports_dir = config.REPORTS_DIR
        reports_dir.mkdir(parents=True, exist_ok=True)
        history_file = reports_dir / "runs_history.json"
        history = []
        if history_file.is_file():
            try:
                with open(history_file, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []
        history.append(report_data)
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # 3. Update global CSV summary
        csv_file = reports_dir / "runs_history.csv"
        file_exists = csv_file.is_file()
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "run_id",
                    "source_name",
                    "model_version",
                    "semantic_version",
                    "model_artifact",
                    "start_time",
                    "end_time",
                    "duration_sec",
                    "total_frames",
                    "vehicles_in",
                    "vehicles_out",
                    "suspicious_snapshots",
                    "duplicates_filtered",
                    "candidates_dir",
                ])
            writer.writerow([
                report_data["run_id"],
                report_data["source_name"],
                report_data["model_version"],
                report_data["semantic_version"],
                report_data["model_artifact"],
                report_data["start_time"],
                report_data["end_time"],
                report_data["duration_seconds"],
                report_data["total_frames_processed"],
                vehicles_in,
                vehicles_out,
                self.total_candidates_saved,
                self.filtered_duplicates_count,
                str(self.candidates_dir),
            ])

        return report_data


def preview_manual_frame(
    video_source: str,
    frame_idx: int,
) -> Tuple[bool, str, Optional[np.ndarray]]:
    """
    Read a single frame from a video file into memory (RGB) for visual inspection
    without writing anything to disk or creating a candidate.
    """
    video_path = Path(video_source)
    if not video_path.is_file():
        return False, f"Video file not found: {video_source}", None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"Failed to open video file: {video_source}", None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return False, f"Unable to read Frame #{frame_idx} from video source.", None

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    info = f"Frame #{frame_idx}" + (f" / {total_frames}" if total_frames > 0 else "")
    return True, info, frame_rgb


def extract_manual_frame_candidate(
    video_source: str,
    frame_idx: int,
    run_dir: Path,
    reason: str = "manual_capture",
    note: str = "",
    semantic_version: str = "v1.0.0",
    initial_status: str = "approved",
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Extract a user-selected frame index directly from a video file,
    perform optional inference for visual preview, and save it as an approved candidate.
    """
    video_path = Path(video_source)
    if not video_path.is_file():
        return False, f"Video file not found: {video_source}", None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"Failed to open video file: {video_source}", None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return False, f"Unable to read Frame #{frame_idx} from video source.", None

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    candidate_id = f"cand_{timestamp}_f{frame_idx:06d}_{reason}"

    img_dir = run_dir / "images"
    preview_dir = run_dir / "previews"
    meta_dir = run_dir / "metadata"
    img_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f"{candidate_id}.jpg"
    preview_path = preview_dir / f"{candidate_id}.jpg"
    meta_path = meta_dir / f"{candidate_id}.json"

    # Save clean original frame for CVAT
    cv2.imwrite(str(img_path), frame)

    # Optional YOLO inference to draw preview boxes
    preview = frame.copy()
    detected_objects = []
    primary_class = "vehicle"
    best_conf = 0.0
    best_box = None

    try:
        from ultralytics import YOLO
        model = YOLO(config.MODEL_NAME)
        res = model(frame, conf=0.25, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                cid = int(b.cls[0])
                cname = model.names.get(cid, "vehicle")
                c_conf = float(b.conf[0])
                xyxy = [int(v) for v in b.xyxy[0]]
                detected_objects.append({
                    "class_name": cname,
                    "confidence": c_conf,
                    "bbox": xyxy,
                })
                cv2.rectangle(preview, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 255), 2)
                cv2.putText(
                    preview,
                    f"{cname} {c_conf:.2f}",
                    (xyxy[0], max(20, xyxy[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
                if c_conf > best_conf:
                    best_conf = c_conf
                    best_box = xyxy
                    primary_class = cname
    except Exception:
        pass

    banner = f"[{semantic_version}] MANUAL CAPTURE (Frame #{frame_idx})"
    cv2.putText(preview, banner, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(preview_path), preview)

    metadata = {
        "candidate_id": candidate_id,
        "frame_idx": frame_idx,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": semantic_version,
        "model_artifact": Path(config.MODEL_NAME).name,
        "model_weights": config.MODEL_NAME,
        "reason": reason,
        "details": {
            "tracker_id": -1,
            "class_name": primary_class,
            "confidence": best_conf,
            "bbox": best_box,
            "note": note,
            "detected_objects": detected_objects,
        },
        "image_file": f"images/{candidate_id}.jpg",
        "preview_file": f"previews/{candidate_id}.jpg",
        "reviewed": initial_status != "pending",
        "status": initial_status,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    status_label = "Approved (sẵn sàng Push CVAT)" if initial_status == "approved" else "Pending (chờ duyệt)"
    return True, f"✅ Đã trích xuất thành công Frame #{frame_idx} (`{candidate_id}`) — Trạng thái: {status_label}!", metadata
