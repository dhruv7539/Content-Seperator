"""
Audio Analyzer Module
Extracts audio features from video for content segmentation.

Features extracted:
- Volume levels (RMS energy)
- Frequency spectrum analysis
- Silence detection
- Music vs speech classification

Performance notes:
- The whole audio track is reshaped into an (N_chunks, samples_per_chunk)
  matrix and a single batched np.fft.rfft is taken. All spectral features
  (centroid, rolloff, flatness) are derived from that one FFT, instead of
  recomputing the FFT 5x per chunk like the original code did.
- ZCR and RMS are also computed in vectorized form across all chunks.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import subprocess
import tempfile
import os
from scipy.io import wavfile
import warnings

warnings.filterwarnings('ignore')


@dataclass
class AudioSegment:
    """Represents an audio segment with its features."""
    start_time: float
    end_time: float
    avg_volume: float
    max_volume: float
    is_silence: bool
    is_music: bool
    spectral_centroid: float
    zero_crossing_rate: float


def _subprocess_creation_flags() -> int:
    """Return CREATE_NO_WINDOW on Windows, 0 elsewhere (attribute is Windows-only)."""
    if os.name == 'nt':
        return getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    return 0


class AudioAnalyzer:
    """
    Analyzes audio track of a video to extract features for content segmentation.
    Uses audio cues to identify ads, intros, outros, and other non-content segments.
    """

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.audio_data = None
        self.sample_rate = None
        self.duration = 0
        self.segments: List[AudioSegment] = []

        self._temp_audio_file = None

    def __del__(self):
        if self._temp_audio_file and os.path.exists(self._temp_audio_file):
            try:
                os.remove(self._temp_audio_file)
            except Exception:
                pass

    def extract_audio(self) -> bool:
        """
        Extract audio from video file using ffmpeg.
        Returns True if successful.
        """
        try:
            fd, self._temp_audio_file = tempfile.mkstemp(suffix='.wav')
            os.close(fd)

            cmd = [
                'ffmpeg', '-y', '-i', self.video_path,
                '-vn',
                '-acodec', 'pcm_s16le',
                '-ar', '22050',
                '-ac', '1',
                self._temp_audio_file
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_subprocess_creation_flags()
            )

            if result.returncode != 0:
                print(f"FFmpeg error: {result.stderr.decode(errors='ignore')}")
                return False

            self.sample_rate, audio_data = wavfile.read(self._temp_audio_file)
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1)
            self.audio_data = audio_data.astype(np.float32) / 32768.0
            self.duration = len(self.audio_data) / self.sample_rate

            return True

        except Exception as e:
            print(f"Error extracting audio: {e}")
            return False

    # --- legacy per-chunk helpers, retained for API compatibility ---

    def calculate_rms(self, audio_chunk: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio_chunk ** 2)))

    def calculate_spectral_centroid(self, audio_chunk: np.ndarray) -> float:
        if len(audio_chunk) < 256:
            return 0.0
        fft = np.fft.rfft(audio_chunk)
        magnitude = np.abs(fft)
        frequencies = np.fft.rfftfreq(len(audio_chunk), 1.0 / self.sample_rate)
        total = magnitude.sum()
        if total == 0:
            return 0.0
        return float(np.sum(frequencies * magnitude) / total)

    def calculate_zero_crossing_rate(self, audio_chunk: np.ndarray) -> float:
        signs = np.sign(audio_chunk)
        crossings = np.sum(np.abs(np.diff(signs)) > 0)
        return float(crossings / len(audio_chunk))

    def calculate_spectral_rolloff(self, audio_chunk: np.ndarray, percentile: float = 0.85) -> float:
        if len(audio_chunk) < 256:
            return 0.0
        fft = np.fft.rfft(audio_chunk)
        magnitude = np.abs(fft) ** 2
        frequencies = np.fft.rfftfreq(len(audio_chunk), 1.0 / self.sample_rate)
        cumsum = np.cumsum(magnitude)
        if cumsum[-1] == 0:
            return 0.0
        rolloff_idx = np.searchsorted(cumsum, percentile * cumsum[-1])
        return float(frequencies[min(rolloff_idx, len(frequencies) - 1)])

    def calculate_spectral_flatness(self, audio_chunk: np.ndarray) -> float:
        if len(audio_chunk) < 256:
            return 0.0
        fft = np.fft.rfft(audio_chunk)
        magnitude = np.abs(fft) + 1e-10
        geometric_mean = np.exp(np.mean(np.log(magnitude)))
        arithmetic_mean = np.mean(magnitude)
        return float(geometric_mean / arithmetic_mean)

    def detect_silence(self, audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
        return self.calculate_rms(audio_chunk) < threshold

    def estimate_music_probability(self, audio_chunk: np.ndarray) -> float:
        if len(audio_chunk) < 256:
            return 0.0
        zcr = self.calculate_zero_crossing_rate(audio_chunk)
        spectral_flatness = self.calculate_spectral_flatness(audio_chunk)
        spectral_rolloff = self.calculate_spectral_rolloff(audio_chunk)
        score = 0.0
        if zcr < 0.1:
            score += 0.3
        if spectral_flatness < 0.3:
            score += 0.3
        if spectral_rolloff > 3000:
            score += 0.4
        return score

    # --- vectorized batch analysis ---

    def analyze_audio(self, segment_duration: float = 1.0,
                      progress_callback=None,
                      silence_threshold: Optional[float] = None,
                      music_threshold: float = 0.6) -> Dict:
        """
        Analyze the entire audio track in one vectorized pass.

        Args:
            segment_duration: Duration of each analysis segment in seconds
            progress_callback: Optional callback for progress updates
            silence_threshold: RMS below this counts as silence. If None,
                an adaptive threshold (max(15th percentile, abs floor)) is used
                so quiet pauses inside speech don't get over-classified as silence.
            music_threshold: music_score above this counts as music

        Returns:
            Dictionary containing all analysis results
        """
        if self.audio_data is None:
            if not self.extract_audio():
                return {'error': 'Failed to extract audio'}

        sr = self.sample_rate
        samples_per_segment = max(1, int(segment_duration * sr))
        num_segments = len(self.audio_data) // samples_per_segment

        if num_segments == 0:
            self.segments = []
            return self.get_analysis_results()

        usable = num_segments * samples_per_segment
        chunks = self.audio_data[:usable].reshape(num_segments, samples_per_segment)

        # Vectorized time-domain features
        rms = np.sqrt(np.mean(chunks ** 2, axis=1))
        max_amp = np.max(np.abs(chunks), axis=1)
        signs = np.sign(chunks)
        zcr = np.count_nonzero(np.diff(signs, axis=1) != 0, axis=1) / float(samples_per_segment)

        # Single batched FFT — all spectral features derive from this
        fft = np.fft.rfft(chunks, axis=1)
        magnitude = np.abs(fft)
        magnitude_sq = magnitude ** 2
        frequencies = np.fft.rfftfreq(samples_per_segment, 1.0 / sr)

        mag_sum = magnitude.sum(axis=1)
        safe_mag_sum = np.where(mag_sum > 0, mag_sum, 1.0)
        spectral_centroid = (frequencies[None, :] * magnitude).sum(axis=1) / safe_mag_sum
        spectral_centroid = np.where(mag_sum > 0, spectral_centroid, 0.0)

        # Spectral rolloff (85th-percentile cumulative energy frequency)
        cum_energy = np.cumsum(magnitude_sq, axis=1)
        total_energy = cum_energy[:, -1:]
        safe_total = np.where(total_energy > 0, total_energy, 1.0)
        target = 0.85 * safe_total
        rolloff_idx = (cum_energy < target).sum(axis=1)
        rolloff_idx = np.clip(rolloff_idx, 0, len(frequencies) - 1)
        spectral_rolloff = np.where(total_energy.flatten() > 0, frequencies[rolloff_idx], 0.0)

        # Spectral flatness (geo mean / arith mean)
        log_mag = np.log(magnitude + 1e-10)
        geo_mean = np.exp(log_mag.mean(axis=1))
        arith_mean = magnitude.mean(axis=1) + 1e-10
        spectral_flatness = geo_mean / arith_mean

        # Music score (same heuristic as before, but vectorized)
        music_score = (
            np.where(zcr < 0.1, 0.3, 0.0)
            + np.where(spectral_flatness < 0.3, 0.3, 0.0)
            + np.where(spectral_rolloff > 3000, 0.4, 0.0)
        )

        if silence_threshold is None:
            # Adaptive: silence is much quieter than typical content. Take a low
            # percentile of RMS as a baseline, then tighten so we don't classify
            # mid-speech pauses as silence.
            adaptive = float(np.percentile(rms, 15)) * 0.5
            silence_threshold = max(min(adaptive, 0.01), 0.002)

        is_silence = rms < silence_threshold
        is_music = music_score > music_threshold

        # Build AudioSegment list
        starts = np.arange(num_segments) * (samples_per_segment / sr)
        ends = starts + (samples_per_segment / sr)

        self.segments = [
            AudioSegment(
                start_time=float(starts[i]),
                end_time=float(ends[i]),
                avg_volume=float(rms[i]),
                max_volume=float(max_amp[i]),
                is_silence=bool(is_silence[i]),
                is_music=bool(is_music[i]),
                spectral_centroid=float(spectral_centroid[i]),
                zero_crossing_rate=float(zcr[i]),
            )
            for i in range(num_segments)
        ]

        if progress_callback:
            progress_callback(1.0)

        return self.get_analysis_results()

    def get_analysis_results(self) -> Dict:
        return {
            'duration': self.duration,
            'sample_rate': self.sample_rate,
            'segments': self.segments,
            'statistics': self._calculate_statistics(),
            'silence_regions': self._find_silence_regions(),
            'music_regions': self._find_music_regions()
        }

    def _calculate_statistics(self) -> Dict:
        if not self.segments:
            return {}
        volumes = np.fromiter((s.avg_volume for s in self.segments), dtype=np.float64)
        centroids = np.fromiter((s.spectral_centroid for s in self.segments), dtype=np.float64)
        return {
            'avg_volume': float(volumes.mean()),
            'std_volume': float(volumes.std()),
            'max_volume': float(volumes.max()),
            'min_volume': float(volumes.min()),
            'avg_spectral_centroid': float(centroids.mean()),
            'silence_ratio': sum(1 for s in self.segments if s.is_silence) / len(self.segments),
            'music_ratio': sum(1 for s in self.segments if s.is_music) / len(self.segments)
        }

    def _find_silence_regions(self, min_duration: float = 2.0) -> List[Tuple[float, float]]:
        regions = []
        start = None
        for seg in self.segments:
            if seg.is_silence:
                if start is None:
                    start = seg.start_time
            else:
                if start is not None:
                    if seg.start_time - start >= min_duration:
                        regions.append((start, seg.start_time))
                    start = None
        if start is not None and self.duration - start >= min_duration:
            regions.append((start, self.duration))
        return regions

    def _find_music_regions(self, min_duration: float = 5.0) -> List[Tuple[float, float]]:
        regions = []
        start = None
        for seg in self.segments:
            if seg.is_music:
                if start is None:
                    start = seg.start_time
            else:
                if start is not None:
                    if seg.start_time - start >= min_duration:
                        regions.append((start, seg.start_time))
                    start = None
        if start is not None and self.duration - start >= min_duration:
            regions.append((start, self.duration))
        return regions

    def get_volume_at_time(self, timestamp: float) -> float:
        for seg in self.segments:
            if seg.start_time <= timestamp < seg.end_time:
                return seg.avg_volume
        return 0.0

    def get_volume_profile(self) -> Tuple[List[float], List[float]]:
        timestamps = [(s.start_time + s.end_time) / 2 for s in self.segments]
        volumes = [s.avg_volume for s in self.segments]
        return timestamps, volumes


def analyze_audio_from_video(video_path: str, segment_duration: float = 1.0) -> Dict:
    analyzer = AudioAnalyzer(video_path)
    return analyzer.analyze_audio(segment_duration=segment_duration)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        results = analyze_audio_from_video(sys.argv[1])
        if 'error' not in results:
            print(f"Audio duration: {results['duration']:.2f}s")
            print(f"Average volume: {results['statistics']['avg_volume']:.4f}")
            print(f"Silence regions: {len(results['silence_regions'])}")
            print(f"Music regions: {len(results['music_regions'])}")
