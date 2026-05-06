"""
Video Analyzer Module
Extracts visual features from video frames for content segmentation.

Features extracted:
- Color histograms (HSV color space)
- Scene change detection
- Motion estimation between frames
- Frame brightness and contrast
- Edge density (visual complexity)

Performance notes:
- Frames are downsampled to a small working size before feature extraction.
  All metrics here (histogram, brightness, contrast, edge density, scene-change
  histogram correlation) are robust to downsampling, so this is a ~10-15x win
  on 1080p video for negligible quality loss.
- brightness + contrast are computed in a single cv2.meanStdDev call.
- The decode loop uses cap.grab() to skip frames cheaply and only retrieves
  the frames we actually analyze.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm


@dataclass
class FrameFeatures:
    """Features extracted from a single video frame."""
    frame_idx: int
    timestamp: float
    color_histogram: np.ndarray
    brightness: float
    contrast: float
    edge_density: float
    dominant_colors: List[Tuple[int, int, int]] = field(default_factory=list)


@dataclass
class SceneChange:
    """Represents a detected scene change."""
    frame_idx: int
    timestamp: float
    confidence: float
    change_type: str  # 'cut', 'fade', 'dissolve'


class VideoAnalyzer:
    """
    Analyzes video frames to extract visual features for content segmentation.
    Uses multiple visual cues to identify non-content segments like ads, intros, etc.
    """

    DEFAULT_WORK_WIDTH = 320

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.frame_features: List[FrameFeatures] = []
        self.scene_changes: List[SceneChange] = []
        self.motion_scores: List[float] = []

    def __del__(self):
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()

    def get_video_info(self) -> Dict:
        """Return basic video information."""
        return {
            'path': self.video_path,
            'fps': self.fps,
            'frame_count': self.frame_count,
            'duration': self.duration,
            'width': self.width,
            'height': self.height
        }

    def _resize_for_work(self, frame: np.ndarray, target_width: int) -> np.ndarray:
        """Downsample a frame so the longest side is target_width. Skip if already smaller."""
        h, w = frame.shape[:2]
        if w <= target_width:
            return frame
        scale = target_width / float(w)
        new_size = (target_width, max(1, int(round(h * scale))))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def extract_color_histogram(self, frame: np.ndarray, bins: int = 32) -> np.ndarray:
        """
        Extract color histogram in HSV color space.
        HSV is more robust to lighting changes than RGB.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        h_hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [bins], [0, 256])

        histogram = np.concatenate([h_hist, s_hist, v_hist]).flatten()
        histogram = histogram / (histogram.sum() + 1e-7)

        return histogram

    def calculate_brightness(self, gray_frame: np.ndarray) -> float:
        """Calculate average brightness from a grayscale frame."""
        return float(np.mean(gray_frame))

    def calculate_contrast(self, gray_frame: np.ndarray) -> float:
        """Calculate contrast (standard deviation of grayscale pixel values)."""
        return float(np.std(gray_frame))

    def calculate_edge_density(self, gray_frame: np.ndarray) -> float:
        """
        Calculate edge density using Canny edge detection.
        Higher edge density = more visual complexity.
        """
        edges = cv2.Canny(gray_frame, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        return float(edge_density)

    def get_dominant_colors(self, frame: np.ndarray, k: int = 3) -> List[Tuple[int, int, int]]:
        """Extract k dominant colors using k-means clustering."""
        pixels = frame.reshape(-1, 3).astype(np.float32)

        sample_size = min(10000, len(pixels))
        indices = np.random.choice(len(pixels), sample_size, replace=False)
        sampled_pixels = pixels[indices]

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(sampled_pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

        colors = [(int(c[2]), int(c[1]), int(c[0])) for c in centers]  # BGR to RGB
        return colors

    def calculate_motion(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
        """
        Calculate motion between two frames using optical flow.
        Returns normalized motion magnitude.
        """
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        return float(np.mean(magnitude))

    def detect_scene_change(self, prev_hist: np.ndarray, curr_hist: np.ndarray,
                           threshold: float = 0.5) -> Tuple[bool, float]:
        """
        Detect scene change by comparing color histograms.
        Returns (is_scene_change, confidence).
        """
        correlation = cv2.compareHist(
            prev_hist.astype(np.float32),
            curr_hist.astype(np.float32),
            cv2.HISTCMP_CORREL
        )

        difference = 1 - correlation
        is_change = difference > threshold

        return is_change, difference

    def analyze_video(self, sample_rate: int = 15, progress_callback=None,
                      compute_motion: bool = False,
                      compute_dominant_colors: bool = False,
                      work_width: int = DEFAULT_WORK_WIDTH) -> Dict:
        """
        Analyze the entire video and extract features.

        Args:
            sample_rate: Analyze every Nth frame (1 = all frames). Default 15
                (~0.5s at 30fps) — plenty for ad/intro/outro detection.
            progress_callback: Optional callback for progress updates
            compute_motion: Whether to compute dense optical flow motion
            compute_dominant_colors: Whether to run k-means dominant color extraction
            work_width: Frames are resized to this width before feature extraction.

        Returns:
            Dictionary containing all analysis results
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.frame_features = []
        self.scene_changes = []
        self.motion_scores = []

        prev_small = None
        prev_histogram = None
        frame_idx = 0

        total_frames = max(1, self.frame_count // max(1, sample_rate))
        pbar = tqdm(total=total_frames, desc="Analyzing video", disable=progress_callback is not None)

        while True:
            ret = self.cap.grab()
            if not ret:
                break

            if frame_idx % sample_rate != 0:
                frame_idx += 1
                continue

            ret, frame = self.cap.retrieve()
            if not ret:
                break

            timestamp = frame_idx / self.fps if self.fps > 0 else 0.0

            small = self._resize_for_work(frame, work_width)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            histogram = self.extract_color_histogram(small)

            mean, std = cv2.meanStdDev(gray)
            brightness = float(mean[0, 0])
            contrast = float(std[0, 0])

            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.count_nonzero(edges)) / edges.size

            dominant_colors = self.get_dominant_colors(small) if compute_dominant_colors else []

            features = FrameFeatures(
                frame_idx=frame_idx,
                timestamp=timestamp,
                color_histogram=histogram,
                brightness=brightness,
                contrast=contrast,
                edge_density=edge_density,
                dominant_colors=dominant_colors
            )
            self.frame_features.append(features)

            if prev_histogram is not None:
                if compute_motion and prev_small is not None:
                    motion = self.calculate_motion(prev_small, small)
                    self.motion_scores.append(motion)

                is_change, confidence = self.detect_scene_change(prev_histogram, histogram)
                if is_change:
                    change_type = 'cut' if confidence > 0.7 else 'fade'
                    self.scene_changes.append(SceneChange(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        confidence=confidence,
                        change_type=change_type
                    ))

            prev_small = small
            prev_histogram = histogram
            frame_idx += 1

            pbar.update(1)
            if progress_callback and self.frame_count > 0:
                progress_callback(frame_idx / self.frame_count)

        pbar.close()

        return self.get_analysis_results()

    def get_analysis_results(self) -> Dict:
        """Return all analysis results as a dictionary."""
        return {
            'video_info': self.get_video_info(),
            'frame_features': self.frame_features,
            'scene_changes': self.scene_changes,
            'motion_scores': self.motion_scores,
            'statistics': self._calculate_statistics()
        }

    def _calculate_statistics(self) -> Dict:
        """Calculate summary statistics from the analysis."""
        if not self.frame_features:
            return {}

        brightness_values = np.fromiter((f.brightness for f in self.frame_features), dtype=np.float64)
        contrast_values = np.fromiter((f.contrast for f in self.frame_features), dtype=np.float64)
        edge_values = np.fromiter((f.edge_density for f in self.frame_features), dtype=np.float64)

        return {
            'avg_brightness': float(brightness_values.mean()),
            'std_brightness': float(brightness_values.std()),
            'avg_contrast': float(contrast_values.mean()),
            'std_contrast': float(contrast_values.std()),
            'avg_edge_density': float(edge_values.mean()),
            'std_edge_density': float(edge_values.std()),
            'num_scene_changes': len(self.scene_changes),
            'avg_motion': float(np.mean(self.motion_scores)) if self.motion_scores else 0,
            'scene_change_rate': len(self.scene_changes) / self.duration if self.duration > 0 else 0
        }

    def get_frame_at_time(self, timestamp: float) -> Optional[np.ndarray]:
        """Get a specific frame at the given timestamp."""
        frame_idx = int(timestamp * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None

    def get_thumbnail(self, timestamp: float, width: int = 160, height: int = 90) -> Optional[np.ndarray]:
        """Get a thumbnail image at the given timestamp."""
        frame = self.get_frame_at_time(timestamp)
        if frame is not None:
            return cv2.resize(frame, (width, height))
        return None


def analyze_video_file(video_path: str, sample_rate: int = 15) -> Dict:
    """
    Convenience function to analyze a video file.

    Args:
        video_path: Path to the video file
        sample_rate: Analyze every Nth frame

    Returns:
        Analysis results dictionary
    """
    analyzer = VideoAnalyzer(video_path)
    return analyzer.analyze_video(sample_rate=sample_rate)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        results = analyze_video_file(sys.argv[1])
        print(f"Video duration: {results['video_info']['duration']:.2f}s")
        print(f"Scene changes detected: {len(results['scene_changes'])}")
        print(f"Average motion: {results['statistics']['avg_motion']:.4f}")
