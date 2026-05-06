"""
Multimodal Segmentation Module
Combines visual and audio features to segment video into content and non-content.

Segment types:
- core_content: Main video content
- ad: Advertisement/sponsorship
- intro: Video introduction
- outro: Video ending/credits
- transition: Transition screens, cards
- silence: Dead air, silence
- recap: Repeated content
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
from concurrent.futures import ThreadPoolExecutor
import json
import os

try:
    from .video_analyzer import VideoAnalyzer, FrameFeatures, SceneChange
    from .audio_analyzer import AudioAnalyzer, AudioSegment
except ImportError:
    from video_analyzer import VideoAnalyzer, FrameFeatures, SceneChange
    from audio_analyzer import AudioAnalyzer, AudioSegment


class SegmentType(Enum):
    """Types of video segments."""
    CORE_CONTENT = "core_content"
    AD = "ad"
    INTRO = "intro"
    OUTRO = "outro"
    TRANSITION = "transition"
    SILENCE = "silence"
    RECAP = "recap"
    UNKNOWN = "unknown"


@dataclass
class VideoSegment:
    """Represents a classified video segment."""
    start_time: float
    end_time: float
    segment_type: SegmentType
    confidence: float
    features: Dict = field(default_factory=dict)
    
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time
    
    def to_dict(self) -> Dict:
        return {
            'start_time': self.start_time,
            'end_time': self.end_time,
            'start_formatted': self._format_time(self.start_time),
            'end_formatted': self._format_time(self.end_time),
            'duration': self.duration,
            'type': self.segment_type.value,
            'confidence': self.confidence,
            'features': self.features
        }
    
    @staticmethod
    def _format_time(seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


@dataclass
class SegmentationResult:
    """Complete segmentation results for a video."""
    video_path: str
    duration: float
    segments: List[VideoSegment]
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'video_path': self.video_path,
            'duration': self.duration,
            'num_segments': len(self.segments),
            'segments': [s.to_dict() for s in self.segments],
            'summary': self._generate_summary(),
            'metadata': self.metadata
        }
    
    def _generate_summary(self) -> Dict:
        """Generate summary statistics."""
        type_durations = {}
        type_counts = {}
        
        for seg in self.segments:
            t = seg.segment_type.value
            type_durations[t] = type_durations.get(t, 0) + seg.duration
            type_counts[t] = type_counts.get(t, 0) + 1
        
        return {
            'type_durations': type_durations,
            'type_counts': type_counts,
            'content_ratio': type_durations.get('core_content', 0) / self.duration if self.duration > 0 else 0,
            'ad_ratio': type_durations.get('ad', 0) / self.duration if self.duration > 0 else 0
        }
    
    def save(self, output_path: str):
        """Save segmentation results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, input_path: str) -> 'SegmentationResult':
        """Load segmentation results from JSON file."""
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        segments = []
        for s in data['segments']:
            segments.append(VideoSegment(
                start_time=s['start_time'],
                end_time=s['end_time'],
                segment_type=SegmentType(s['type']),
                confidence=s['confidence'],
                features=s.get('features', {})
            ))
        
        return cls(
            video_path=data['video_path'],
            duration=data['duration'],
            segments=segments,
            metadata=data.get('metadata', {})
        )


class MultimodalSegmenter:
    """
    Segments video into content and non-content using multimodal analysis.
    Combines visual features, audio features, and temporal patterns.
    """
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.video_analyzer = VideoAnalyzer(video_path)
        self.audio_analyzer = AudioAnalyzer(video_path)
        
        self.video_features = None
        self.audio_features = None
        self.segments: List[VideoSegment] = []
        
        self.thresholds = {
            'scene_change_density': 0.5,
            'brightness_change': 50,
            'volume_spike': 0.3,
            'silence_threshold': 0.02,
            'music_threshold': 0.6,
            'min_segment_duration': 3.0,
            'ad_duration_range': (15, 180),
            'intro_max_duration': 60,
            'outro_max_from_end': 120
        }
    
    def analyze(self, video_sample_rate: int = 15, audio_segment_duration: float = 1.0,
                progress_callback=None) -> SegmentationResult:
        """
        Perform complete multimodal analysis and segmentation.

        Video and audio analysis run concurrently — audio extraction is
        ffmpeg-bound and the FFT batch releases the GIL, so this overlaps
        cleanly with the OpenCV decode loop.

        Args:
            video_sample_rate: Analyze every Nth video frame (default 15 ≈ 0.5s @ 30fps)
            audio_segment_duration: Duration of audio analysis segments
            progress_callback: Optional callback for progress updates

        Returns:
            SegmentationResult containing all detected segments
        """
        if progress_callback:
            progress_callback(0.0, "Analyzing video + audio in parallel...")

        with ThreadPoolExecutor(max_workers=2) as ex:
            audio_future = ex.submit(
                self.audio_analyzer.analyze_audio,
                segment_duration=audio_segment_duration,
            )
            video_future = ex.submit(
                self.video_analyzer.analyze_video,
                sample_rate=video_sample_rate,
                progress_callback=(
                    (lambda p: progress_callback(min(0.7, p * 0.7), "Analyzing video..."))
                    if progress_callback else None
                ),
            )
            self.video_features = video_future.result()
            self.audio_features = audio_future.result()

        if progress_callback:
            progress_callback(0.75, "Detecting segments...")
        self._build_feature_caches()

        # Volume-driven ad regions: ads in the test corpus are consistently
        # 2-3x louder than content, even when no music heuristic fires.
        # This directly finds high-volume runs in audio and uses them as
        # anchor boundaries — much more reliable than scene-change cuts
        # alone for the soft transitions in modern ads.
        ad_regions = self._find_loud_ad_regions()

        self._detect_segments(extra_boundaries=ad_regions)

        if progress_callback:
            progress_callback(0.9, "Classifying segments...")
        self._classify_segments(loud_ad_regions=ad_regions)

        self._merge_adjacent_segments()
        self._smooth_classifications()
        self._force_intro_outro()
        self._merge_adjacent_segments()

        if progress_callback:
            progress_callback(1.0, "Complete")
        
        return SegmentationResult(
            video_path=self.video_path,
            duration=self.video_analyzer.duration,
            segments=self.segments,
            metadata={
                'video_info': self.video_features['video_info'],
                'audio_duration': self.audio_features.get('duration', 0),
                'analysis_settings': {
                    'video_sample_rate': video_sample_rate,
                    'audio_segment_duration': audio_segment_duration
                }
            }
        )
    
    def _find_loud_ad_regions(self,
                              ad_min: float = 12.0,
                              ad_max: float = 90.0,
                              z_threshold: float = 1.4,
                              ratio_threshold: float = 1.5) -> List[Tuple[float, float]]:
        """Find ad-candidate regions by sustained-volume detection.

        Modern ads tend to be ~2x louder than content even when no music
        cue triggers. We compute the median content-volume baseline (after
        removing silence), then mark windows where RMS exceeds either a
        z-score threshold or a multiplier of the baseline. Consecutive
        flagged windows of total duration in [ad_min, ad_max] become
        candidate ad regions.
        """
        if self._au_start.size == 0:
            return []

        vol = self._au_volume.copy()
        silence = self._au_silence
        non_silence = vol[~silence]
        if non_silence.size < 10:
            return []

        baseline = float(np.median(non_silence))
        # Robust spread (MAD scaled to ~std)
        mad = float(np.median(np.abs(non_silence - baseline))) * 1.4826 + 1e-9
        z = (vol - baseline) / mad

        loud = (~silence) & ((z > z_threshold) | (vol > ratio_threshold * baseline))

        # Smooth: 5-window majority filter (5x audio_segment_duration ≈ 5s)
        if loud.size > 5:
            kernel = np.ones(5, dtype=int)
            counts = np.convolve(loud.astype(int), kernel, mode='same')
            loud = counts >= 3

        # Find contiguous True runs
        regions = []
        in_run = False
        run_start_idx = 0
        seg_dur = float(self._au_start[1] - self._au_start[0]) if self._au_start.size > 1 else 1.0
        for i, v in enumerate(loud):
            if v and not in_run:
                run_start_idx = i
                in_run = True
            elif not v and in_run:
                start_t = float(self._au_start[run_start_idx])
                end_t = float(self._au_start[i])
                dur = end_t - start_t
                if ad_min <= dur <= ad_max:
                    regions.append((start_t, end_t))
                in_run = False
        if in_run:
            start_t = float(self._au_start[run_start_idx])
            end_t = float(self._au_start[-1] + seg_dur)
            if ad_min <= end_t - start_t <= ad_max:
                regions.append((start_t, end_t))

        return regions

    def _detect_segments(self, extra_boundaries: Optional[List[Tuple[float, float]]] = None):
        """Detect segment boundaries using scene changes and audio transitions."""
        boundaries = [0.0]

        for sc in self.video_features.get('scene_changes', []):
            if sc.confidence > 0.4:
                boundaries.append(sc.timestamp)

        audio_segments = self.audio_features.get('segments', [])
        for i in range(1, len(audio_segments)):
            prev_seg = audio_segments[i - 1]
            curr_seg = audio_segments[i]

            if abs(curr_seg.avg_volume - prev_seg.avg_volume) > self.thresholds['volume_spike']:
                boundaries.append(curr_seg.start_time)

            if prev_seg.is_silence != curr_seg.is_silence:
                boundaries.append(curr_seg.start_time)

            if prev_seg.is_music != curr_seg.is_music:
                boundaries.append(curr_seg.start_time)

        # Force boundaries at ad-region edges so loud ads can be carved out
        # from surrounding content even when scene/volume cues are weak.
        if extra_boundaries:
            for s, e in extra_boundaries:
                boundaries.append(s)
                boundaries.append(e)

        boundaries.append(self.video_analyzer.duration)
        boundaries = sorted(set(boundaries))

        merged_boundaries = [boundaries[0]]
        for b in boundaries[1:]:
            if b - merged_boundaries[-1] >= self.thresholds['min_segment_duration']:
                merged_boundaries.append(b)

        if merged_boundaries[-1] < self.video_analyzer.duration:
            merged_boundaries.append(self.video_analyzer.duration)

        self.segments = []
        for i in range(len(merged_boundaries) - 1):
            self.segments.append(VideoSegment(
                start_time=merged_boundaries[i],
                end_time=merged_boundaries[i + 1],
                segment_type=SegmentType.UNKNOWN,
                confidence=0.0
            ))

    def _classify_segments(self, loud_ad_regions: Optional[List[Tuple[float, float]]] = None):
        """Classify each segment based on multimodal features."""
        loud_ad_regions = loud_ad_regions or []
        for segment in self.segments:
            features = self._extract_segment_features(segment)
            segment.features = features

            # Strong prior: if this segment overlaps a loud-ad region by >50%
            # of its duration AND has the visual profile of an ad (multiple
            # scene cuts per 30s) — classify as AD directly. The scene-cut
            # check rejects sustained-loud content passages that aren't ads.
            ad_overlap = 0.0
            for s, e in loud_ad_regions:
                overlap = max(0.0, min(e, segment.end_time) - max(s, segment.start_time))
                ad_overlap += overlap
            scd = features.get('scene_change_density', 0)
            if (segment.duration > 0
                and ad_overlap / segment.duration > 0.5
                and scd > 0.04):
                segment.segment_type = SegmentType.AD
                segment.confidence = 0.85
                continue

            segment_type, confidence = self._classify_single_segment(segment, features)
            segment.segment_type = segment_type
            segment.confidence = confidence

    def _force_intro_outro(self):
        """Force first/last segments to intro/outro when they look like one.

        Modern intros and outros often lack the music/silence cues the old
        heuristic relied on, so we apply a positional prior. The first
        non-silence segment that ends within the intro window becomes intro;
        the last non-silence segment that ends near the video tail becomes
        outro. This explicitly overrides AD if the AD classification only
        came from positional priors (not loud-ad anchoring).
        """
        if not self.segments:
            return

        intro_max = self.thresholds['intro_max_duration']
        outro_window = self.thresholds['outro_max_from_end']
        duration = self.video_analyzer.duration

        # Intro: first non-silence segment ending early
        for seg in self.segments:
            if seg.segment_type == SegmentType.SILENCE:
                continue
            if seg.end_time <= intro_max + 5:
                seg.segment_type = SegmentType.INTRO
                seg.confidence = max(seg.confidence, 0.7)
            break

        # Outro: walk back from the end, skipping trailing silence, and
        # promote the first non-silence segment we hit to OUTRO if it sits
        # within the final outro window. If that segment is much longer
        # than a typical outro, only its tail (last ~30s) becomes OUTRO —
        # we split it so the body remains content.
        typical_outro_max = 45.0
        for i in range(len(self.segments) - 1, -1, -1):
            seg = self.segments[i]
            if seg.segment_type == SegmentType.SILENCE:
                continue
            if duration - seg.start_time > outro_window:
                break

            if seg.duration > typical_outro_max:
                # Carve off the tail as a new OUTRO segment, leave the
                # head as whatever it was (content/ad) so we don't
                # over-attribute outro time.
                split_t = max(seg.start_time, seg.end_time - typical_outro_max)
                outro_seg = VideoSegment(
                    start_time=split_t,
                    end_time=seg.end_time,
                    segment_type=SegmentType.OUTRO,
                    confidence=0.7,
                    features=dict(seg.features),
                )
                seg.end_time = split_t
                self.segments.insert(i + 1, outro_seg)
            else:
                seg.segment_type = SegmentType.OUTRO
                seg.confidence = max(seg.confidence, 0.7)
            break
    
    def _build_feature_caches(self):
        """Pre-build numpy arrays of frame/audio features for fast slicing.

        Without this, `_extract_segment_features` was O(N_segments × N_frames)
        Python-list comprehensions; this turns each per-segment call into a
        binary search + numpy slice.
        """
        ff = self.video_features.get('frame_features', [])
        if ff:
            self._ff_ts = np.fromiter((f.timestamp for f in ff), dtype=np.float64, count=len(ff))
            self._ff_brightness = np.fromiter((f.brightness for f in ff), dtype=np.float64, count=len(ff))
            self._ff_contrast = np.fromiter((f.contrast for f in ff), dtype=np.float64, count=len(ff))
            self._ff_edge = np.fromiter((f.edge_density for f in ff), dtype=np.float64, count=len(ff))
        else:
            self._ff_ts = np.empty(0, dtype=np.float64)
            self._ff_brightness = np.empty(0, dtype=np.float64)
            self._ff_contrast = np.empty(0, dtype=np.float64)
            self._ff_edge = np.empty(0, dtype=np.float64)

        sc = self.video_features.get('scene_changes', [])
        self._sc_ts = (
            np.fromiter((s.timestamp for s in sc), dtype=np.float64, count=len(sc))
            if sc else np.empty(0, dtype=np.float64)
        )

        au = self.audio_features.get('segments', [])
        if au:
            self._au_start = np.fromiter((s.start_time for s in au), dtype=np.float64, count=len(au))
            self._au_volume = np.fromiter((s.avg_volume for s in au), dtype=np.float64, count=len(au))
            self._au_max = np.fromiter((s.max_volume for s in au), dtype=np.float64, count=len(au))
            self._au_silence = np.fromiter((s.is_silence for s in au), dtype=bool, count=len(au))
            self._au_music = np.fromiter((s.is_music for s in au), dtype=bool, count=len(au))
            self._au_centroid = np.fromiter((s.spectral_centroid for s in au), dtype=np.float64, count=len(au))
        else:
            self._au_start = np.empty(0, dtype=np.float64)
            self._au_volume = np.empty(0, dtype=np.float64)
            self._au_max = np.empty(0, dtype=np.float64)
            self._au_silence = np.empty(0, dtype=bool)
            self._au_music = np.empty(0, dtype=bool)
            self._au_centroid = np.empty(0, dtype=np.float64)

    def _extract_segment_features(self, segment: VideoSegment) -> Dict:
        """Extract combined features for a segment using cached arrays + searchsorted."""
        features = {}
        s, e = segment.start_time, segment.end_time

        if self._ff_ts.size:
            i0 = np.searchsorted(self._ff_ts, s, side='left')
            i1 = np.searchsorted(self._ff_ts, e, side='left')
            if i1 > i0:
                bright = self._ff_brightness[i0:i1]
                features['avg_brightness'] = float(bright.mean())
                features['std_brightness'] = float(bright.std())
                features['avg_contrast'] = float(self._ff_contrast[i0:i1].mean())
                features['avg_edge_density'] = float(self._ff_edge[i0:i1].mean())

        if self._sc_ts.size:
            i0 = np.searchsorted(self._sc_ts, s, side='left')
            i1 = np.searchsorted(self._sc_ts, e, side='left')
            sc_count = int(i1 - i0)
        else:
            sc_count = 0
        features['scene_change_count'] = sc_count
        features['scene_change_density'] = sc_count / segment.duration if segment.duration > 0 else 0

        if self._au_start.size:
            i0 = np.searchsorted(self._au_start, s, side='left')
            i1 = np.searchsorted(self._au_start, e, side='left')
            if i1 > i0:
                features['avg_volume'] = float(self._au_volume[i0:i1].mean())
                features['max_volume'] = float(self._au_max[i0:i1].max())
                n = i1 - i0
                features['silence_ratio'] = float(self._au_silence[i0:i1].sum()) / n
                features['music_ratio'] = float(self._au_music[i0:i1].sum()) / n
                features['avg_spectral_centroid'] = float(self._au_centroid[i0:i1].mean())

        features['is_near_start'] = segment.start_time < self.thresholds['intro_max_duration']
        features['is_near_end'] = (self.video_analyzer.duration - segment.end_time) < self.thresholds['outro_max_from_end']
        features['duration'] = segment.duration

        return features
    
    def _classify_single_segment(self, segment: VideoSegment, features: Dict) -> Tuple[SegmentType, float]:
        """Classify a single segment based on its features.

        AD classification is delegated to the loud-ad-region detector
        (see `_find_loud_ad_regions` and `_classify_segments`). This rule
        path only emits non-AD types: silence, intro, outro, transition,
        or core_content. Doubling up AD scoring here used to over-fire on
        any louder-than-average content block.
        """
        scores = {
            SegmentType.CORE_CONTENT: 0.0,
            SegmentType.INTRO: 0.0,
            SegmentType.OUTRO: 0.0,
            SegmentType.TRANSITION: 0.0,
            SegmentType.SILENCE: 0.0
        }

        silence_ratio = features.get('silence_ratio', 0)
        if silence_ratio > 0.8:
            scores[SegmentType.SILENCE] += 0.9

        music_ratio = features.get('music_ratio', 0)
        duration = features.get('duration', 0)

        if features.get('is_near_start', False) and duration < self.thresholds['intro_max_duration']:
            if music_ratio > 0.5 or features.get('std_brightness', 0) > 30:
                scores[SegmentType.INTRO] += 0.5

        if features.get('is_near_end', False):
            if music_ratio > 0.5 or silence_ratio > 0.3:
                scores[SegmentType.OUTRO] += 0.5

        edge_density = features.get('avg_edge_density', 0)
        if edge_density < 0.02 and features.get('std_brightness', float('inf')) < 10:
            scores[SegmentType.TRANSITION] += 0.5

        max_score = max(scores.values())
        if max_score < 0.3:
            return SegmentType.CORE_CONTENT, 0.7

        best_type = max(scores, key=scores.get)
        confidence = min(scores[best_type] + 0.3, 1.0)
        return best_type, confidence
    
    def _merge_adjacent_segments(self):
        """Merge adjacent segments of the same type."""
        if len(self.segments) < 2:
            return
        
        merged = [self.segments[0]]
        
        for segment in self.segments[1:]:
            prev = merged[-1]
            
            if (segment.segment_type == prev.segment_type and
                abs(segment.start_time - prev.end_time) < 2.0):
                
                merged_features = {}
                for key in set(prev.features.keys()) | set(segment.features.keys()):
                    if key in prev.features and key in segment.features:
                        if isinstance(prev.features[key], (int, float)):
                            total_duration = prev.duration + segment.duration
                            merged_features[key] = (
                                prev.features[key] * prev.duration +
                                segment.features[key] * segment.duration
                            ) / total_duration
                        else:
                            merged_features[key] = segment.features[key]
                    else:
                        merged_features[key] = prev.features.get(key, segment.features.get(key))
                
                prev.end_time = segment.end_time
                prev.confidence = (prev.confidence + segment.confidence) / 2
                prev.features = merged_features
            else:
                merged.append(segment)

        self.segments = merged

    def _smooth_classifications(self,
                                min_non_content_duration: float = 6.0,
                                ad_join_gap: float = 8.0):
        """Post-classification cleanup.

        Two passes:
        1. Drop tiny non-content "blips" (< min_non_content_duration) that sit
           between two core_content segments. The boundary detector creates
           these from speech pauses / volume jitter; they almost never
           correspond to a real ad/intro/outro.
        2. Bridge fragmented ads: if a short core_content (< ad_join_gap) is
           sandwiched between two AD segments, relabel it as AD so the ad
           comes back as one block.
        """
        if not self.segments:
            return

        # Pass 1: blips inside content → content
        for i in range(1, len(self.segments) - 1):
            seg = self.segments[i]
            prev = self.segments[i - 1]
            nxt = self.segments[i + 1]
            if (seg.segment_type not in (SegmentType.CORE_CONTENT, SegmentType.UNKNOWN)
                and seg.duration < min_non_content_duration
                and prev.segment_type == SegmentType.CORE_CONTENT
                and nxt.segment_type == SegmentType.CORE_CONTENT):
                seg.segment_type = SegmentType.CORE_CONTENT
                seg.confidence = min(seg.confidence, 0.6)

        # Pass 2: bridge AD…content…AD when middle is short
        for i in range(1, len(self.segments) - 1):
            seg = self.segments[i]
            prev = self.segments[i - 1]
            nxt = self.segments[i + 1]
            if (seg.segment_type == SegmentType.CORE_CONTENT
                and seg.duration < ad_join_gap
                and prev.segment_type == SegmentType.AD
                and nxt.segment_type == SegmentType.AD):
                seg.segment_type = SegmentType.AD
                seg.confidence = min(prev.confidence, nxt.confidence)


class GroundTruthSegmenter:
    """
    Creates segmentation from ground truth JSON files.
    Uses the provided video_info files which contain exact ad insertion points.
    """
    
    def __init__(self, video_path: str, info_path: str):
        self.video_path = video_path
        self.info_path = info_path
        
        with open(info_path, 'r') as f:
            self.info = json.load(f)
    
    TYPE_MAP = {
        'video_content': SegmentType.CORE_CONTENT,
        'content': SegmentType.CORE_CONTENT,
        'ad': SegmentType.AD,
        'advertisement': SegmentType.AD,
        'self_promotion': SegmentType.AD,
        'sponsorship': SegmentType.AD,
        'intro': SegmentType.INTRO,
        'outro': SegmentType.OUTRO,
        'filler': SegmentType.TRANSITION,
        'transition': SegmentType.TRANSITION,
        'recap': SegmentType.RECAP,
        'silence': SegmentType.SILENCE,
    }

    def get_segmentation(self) -> SegmentationResult:
        """Create segmentation result from ground truth data.

        Handles both the legacy schema (timeline_segments with video_content/ad)
        and the new 2026 schema (timeline_segments with intro/outro/ad/
        self_promotion/filler/video_content). When timeline_segments is missing
        but inserted_segments is present, we synthesize a full timeline by
        filling the gaps with core_content.
        """
        timeline = self.info.get('timeline_segments') or []

        if not timeline and self.info.get('inserted_segments'):
            timeline = self._synthesize_timeline()

        segments = []
        for ts in timeline:
            start_time = ts['final_video_start_seconds']
            end_time = ts['final_video_end_seconds']
            raw_type = ts.get('type') or ts.get('segment_type', '')
            seg_type = self.TYPE_MAP.get(raw_type, SegmentType.UNKNOWN)

            segments.append(VideoSegment(
                start_time=start_time,
                end_time=end_time,
                segment_type=seg_type,
                confidence=1.0,
                features={
                    'source': 'ground_truth',
                    'original_type': raw_type,
                    'segment_filename': ts.get('segment_filename', ts.get('ad_filename', '')),
                    'segment_index': ts.get('segment_index', 0),
                }
            ))

        duration = (
            self.info.get('output_duration_seconds')
            or self.info.get('original_video_duration_seconds')
            or (segments[-1].end_time if segments else 0)
        )

        return SegmentationResult(
            video_path=self.video_path,
            duration=duration,
            segments=segments,
            metadata={
                'source': 'ground_truth',
                'video_filename': self.info.get('video_filename', ''),
                'original_duration': self.info.get('original_video_duration_seconds', 0),
                'num_inserted': self.info.get('num_segments_inserted', self.info.get('num_ads_inserted', 0)),
                'total_inserted_duration': self.info.get(
                    'total_inserted_duration_seconds',
                    self.info.get('total_ads_duration_seconds', 0),
                ),
                'taxonomy': self.info.get('non_content_taxonomy', []),
            }
        )

    def _synthesize_timeline(self) -> List[Dict]:
        """Build a full timeline from inserted_segments by filling gaps with content."""
        inserted = sorted(
            self.info['inserted_segments'],
            key=lambda s: s['final_video_start_seconds']
        )
        duration = self.info.get('output_duration_seconds', 0) or (
            inserted[-1]['final_video_end_seconds'] if inserted else 0
        )

        timeline = []
        cursor = 0.0
        for seg in inserted:
            start = seg['final_video_start_seconds']
            end = seg['final_video_end_seconds']
            if start > cursor:
                timeline.append({
                    'type': 'video_content',
                    'final_video_start_seconds': cursor,
                    'final_video_end_seconds': start,
                })
            timeline.append({
                'type': seg.get('segment_type', 'ad'),
                'final_video_start_seconds': start,
                'final_video_end_seconds': end,
                'segment_filename': seg.get('segment_filename', ''),
                'segment_index': seg.get('segment_index', 0),
            })
            cursor = end
        if cursor < duration:
            timeline.append({
                'type': 'video_content',
                'final_video_start_seconds': cursor,
                'final_video_end_seconds': duration,
            })
        return timeline


def segment_video(video_path: str, info_path: Optional[str] = None,
                  use_ground_truth: bool = False,
                  progress_callback=None) -> SegmentationResult:
    """
    Main function to segment a video.
    
    Args:
        video_path: Path to the video file
        info_path: Optional path to ground truth info JSON
        use_ground_truth: If True and info_path is provided, use ground truth
        progress_callback: Optional callback for progress updates
        
    Returns:
        SegmentationResult containing all detected segments
    """
    if use_ground_truth and info_path and os.path.exists(info_path):
        segmenter = GroundTruthSegmenter(video_path, info_path)
        return segmenter.get_segmentation()
    
    segmenter = MultimodalSegmenter(video_path)
    return segmenter.analyze(progress_callback=progress_callback)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        info_path = sys.argv[2] if len(sys.argv) > 2 else None
        
        result = segment_video(video_path, info_path, use_ground_truth=bool(info_path))
        
        print(f"\nSegmentation Results for: {video_path}")
        print(f"Duration: {result.duration:.2f}s")
        print(f"Segments found: {len(result.segments)}")
        print("\nSegment breakdown:")
        
        for seg in result.segments:
            print(f"  [{seg.start_time:7.2f}s - {seg.end_time:7.2f}s] "
                  f"{seg.segment_type.value:15s} (confidence: {seg.confidence:.2f})")
