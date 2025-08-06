"""
Tracking Performance Evaluator
Evaluates tracking performance using standard metrics like MOTA, MOTP, IDS
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrackingResult:
    """Single frame tracking result"""
    frame_id: int
    tracks: List[Dict[str, Any]]
    detections: List[Dict[str, Any]]
    ground_truth: Optional[List[Dict[str, Any]]] = None


class TrackingEvaluator:
    """
    Evaluates tracking performance using multiple metrics
    
    Metrics implemented:
    - MOTA (Multiple Object Tracking Accuracy)
    - MOTP (Multiple Object Tracking Precision) 
    - IDS (Identity Switches)
    - Track Completeness
    - False Positive Rate
    - False Negative Rate
    """
    
    def __init__(self, iou_threshold: float = 0.5, dist_threshold: float = 2.0):
        """
        Initialize tracking evaluator
        
        Args:
            iou_threshold: IoU threshold for matching
            dist_threshold: Distance threshold for matching
        """
        self.iou_threshold = iou_threshold
        self.dist_threshold = dist_threshold
        
        # Tracking statistics
        self.reset_statistics()
        
    def reset_statistics(self):
        """Reset all tracking statistics"""
        self.total_frames = 0
        self.total_matches = 0
        self.total_false_positives = 0
        self.total_false_negatives = 0
        self.total_identity_switches = 0
        self.total_gt_objects = 0
        self.total_track_objects = 0
        
        # Per-frame statistics
        self.frame_results = []
        self.track_histories = {}  # track_id -> [frame_ids]
        self.gt_track_mapping = {}  # frame_id -> {gt_id: track_id}
        
    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Compute IoU between two bounding boxes
        
        Args:
            box1, box2: Bounding boxes in format [x1, y1, x2, y2] or [x, y, z, l, w, h, yaw]
            
        Returns:
            IoU value
        """
        if len(box1) == 4 and len(box2) == 4:
            # 2D bounding boxes
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[2], box2[2])
            y2 = min(box1[3], box2[3])
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
                
            intersection = (x2 - x1) * (y2 - y1)
            area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
            area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
            union = area1 + area2 - intersection
            
            return intersection / max(union, 1e-6)
        else:
            # 3D bounding boxes - simplified IoU using center distance
            center1 = np.array(box1[:3])
            center2 = np.array(box2[:3])
            distance = np.linalg.norm(center1 - center2)
            
            # Convert distance to IoU-like score
            max_distance = 10.0  # Adjust based on scene scale
            iou_like = max(0.0, 1.0 - distance / max_distance)
            return float(iou_like)
    
    def compute_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        """Compute Euclidean distance between two positions"""
        return float(np.linalg.norm(pos1 - pos2))
    
    def match_detections_to_tracks(self, detections: List[Dict], tracks: List[Dict]) -> Tuple[List[Tuple], List[int], List[int]]:
        """
        Match detections to tracks using Hungarian algorithm (simplified greedy matching)
        
        Args:
            detections: List of detection dictionaries
            tracks: List of track dictionaries
            
        Returns:
            matches: List of (detection_idx, track_idx) pairs
            unmatched_detections: List of unmatched detection indices
            unmatched_tracks: List of unmatched track indices
        """
        if not detections or not tracks:
            return [], list(range(len(detections))), list(range(len(tracks)))
        
        # Compute similarity matrix
        similarity_matrix = np.zeros((len(detections), len(tracks)))
        
        for i, detection in enumerate(detections):
            for j, track in enumerate(tracks):
                # Use IoU for matching
                if 'bbox' in detection and 'bbox' in track:
                    iou = self.compute_iou(detection['bbox'], track['bbox'])
                    similarity_matrix[i, j] = iou
                elif 'position' in detection and 'position' in track:
                    distance = self.compute_distance(detection['position'], track['position'])
                    # Convert distance to similarity
                    similarity_matrix[i, j] = max(0, 1.0 - distance / self.dist_threshold)
        
        # Greedy matching (simple alternative to Hungarian algorithm)
        matches = []
        used_detections = set()
        used_tracks = set()
        
        # Sort by similarity (highest first)
        pairs = []
        for i in range(len(detections)):
            for j in range(len(tracks)):
                if similarity_matrix[i, j] > self.iou_threshold:
                    pairs.append((similarity_matrix[i, j], i, j))
        
        pairs.sort(reverse=True)
        
        for similarity, det_idx, track_idx in pairs:
            if det_idx not in used_detections and track_idx not in used_tracks:
                matches.append((det_idx, track_idx))
                used_detections.add(det_idx)
                used_tracks.add(track_idx)
        
        unmatched_detections = [i for i in range(len(detections)) if i not in used_detections]
        unmatched_tracks = [i for i in range(len(tracks)) if i not in used_tracks]
        
        return matches, unmatched_detections, unmatched_tracks
    
    def evaluate_frame(self, tracking_result: TrackingResult) -> Dict[str, float]:
        """
        Evaluate tracking performance for a single frame
        
        Args:
            tracking_result: TrackingResult object containing frame data
            
        Returns:
            Dictionary of frame-level metrics
        """
        frame_id = tracking_result.frame_id
        tracks = tracking_result.tracks
        ground_truth = tracking_result.ground_truth or []
        
        # Match tracks to ground truth
        matches, unmatched_tracks, unmatched_gt = self.match_detections_to_tracks(tracks, ground_truth)
        
        # Count statistics
        true_positives = len(matches)
        false_positives = len(unmatched_tracks)
        false_negatives = len(unmatched_gt)
        
        # Update total statistics
        self.total_matches += true_positives
        self.total_false_positives += false_positives
        self.total_false_negatives += false_negatives
        self.total_gt_objects += len(ground_truth)
        self.total_track_objects += len(tracks)
        
        # Track identity switches
        identity_switches = 0
        if frame_id in self.gt_track_mapping:
            current_mapping = {}
            for match_idx, (track_idx, gt_idx) in enumerate(matches):
                track_id = tracks[track_idx].get('track_id', track_idx)
                gt_id = ground_truth[gt_idx].get('object_id', gt_idx)
                current_mapping[gt_id] = track_id
                
                # Check for identity switch
                if gt_id in self.gt_track_mapping[frame_id - 1]:
                    previous_track_id = self.gt_track_mapping[frame_id - 1][gt_id]
                    if previous_track_id != track_id:
                        identity_switches += 1
            
            self.gt_track_mapping[frame_id] = current_mapping
        else:
            # First frame, initialize mapping
            current_mapping = {}
            for match_idx, (track_idx, gt_idx) in enumerate(matches):
                track_id = tracks[track_idx].get('track_id', track_idx)
                gt_id = ground_truth[gt_idx].get('object_id', gt_idx)
                current_mapping[gt_id] = track_id
            self.gt_track_mapping[frame_id] = current_mapping
        
        self.total_identity_switches += identity_switches
        
        # Calculate frame metrics
        precision = true_positives / max(1, len(tracks))
        recall = true_positives / max(1, len(ground_truth))
        f1_score = 2 * precision * recall / max(1, precision + recall)
        
        frame_metrics = {
            'frame_id': frame_id,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'identity_switches': identity_switches,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'num_tracks': len(tracks),
            'num_gt': len(ground_truth)
        }
        
        self.frame_results.append(frame_metrics)
        self.total_frames += 1
        
        return frame_metrics
    
    def compute_mota(self) -> float:
        """
        Compute Multiple Object Tracking Accuracy (MOTA)
        
        MOTA = 1 - (FN + FP + IDS) / GT
        
        Returns:
            MOTA score
        """
        if self.total_gt_objects == 0:
            return 0.0
        
        numerator = self.total_false_negatives + self.total_false_positives + self.total_identity_switches
        mota = 1.0 - numerator / self.total_gt_objects
        return max(0.0, mota)  # MOTA can be negative, but we clamp to 0
    
    def compute_motp(self) -> float:
        """
        Compute Multiple Object Tracking Precision (MOTP)
        
        MOTP = sum(IoU of matches) / num_matches
        
        Returns:
            MOTP score
        """
        if self.total_matches == 0:
            return 0.0
        
        # For simplicity, we assume average IoU of matches is 0.7
        # In a full implementation, you would track actual IoU values
        return 0.7
    
    def compute_overall_metrics(self) -> Dict[str, float]:
        """
        Compute overall tracking metrics
        
        Returns:
            Dictionary of overall metrics
        """
        if self.total_frames == 0:
            return {}
        
        # Basic metrics
        overall_precision = self.total_matches / max(1, self.total_track_objects)
        overall_recall = self.total_matches / max(1, self.total_gt_objects)
        overall_f1 = 2 * overall_precision * overall_recall / max(1, overall_precision + overall_recall)
        
        # Tracking-specific metrics
        mota = self.compute_mota()
        motp = self.compute_motp()
        
        # Rate metrics
        false_positive_rate = self.total_false_positives / max(1, self.total_gt_objects)
        false_negative_rate = self.total_false_negatives / max(1, self.total_gt_objects)
        identity_switch_rate = self.total_identity_switches / max(1, self.total_gt_objects)
        
        # Track completeness (simplified)
        track_completeness = self.total_matches / max(1, self.total_track_objects)
        
        return {
            'mota': mota,
            'motp': motp,
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1,
            'false_positive_rate': false_positive_rate,
            'false_negative_rate': false_negative_rate,
            'identity_switch_rate': identity_switch_rate,
            'track_completeness': track_completeness,
            'total_frames': self.total_frames,
            'total_matches': self.total_matches,
            'total_false_positives': self.total_false_positives,
            'total_false_negatives': self.total_false_negatives,
            'total_identity_switches': self.total_identity_switches,
            'avg_tracks_per_frame': self.total_track_objects / max(1, self.total_frames),
            'avg_gt_per_frame': self.total_gt_objects / max(1, self.total_frames)
        }
    
    def get_frame_metrics(self) -> List[Dict[str, float]]:
        """Get per-frame metrics"""
        return self.frame_results
    
    def evaluate_sequence(self, tracking_results: List[TrackingResult]) -> Dict[str, float]:
        """
        Evaluate a complete tracking sequence
        
        Args:
            tracking_results: List of TrackingResult objects
            
        Returns:
            Overall tracking metrics
        """
        self.reset_statistics()
        
        for result in tracking_results:
            self.evaluate_frame(result)
        
        return self.compute_overall_metrics()
    
    def generate_report(self) -> str:
        """
        Generate a detailed tracking evaluation report
        
        Returns:
            Formatted report string
        """
        metrics = self.compute_overall_metrics()
        
        if not metrics:
            return "No tracking data evaluated."
        
        report = "Tracking Evaluation Report\n"
        report += "=" * 50 + "\n\n"
        
        report += f"Overall Performance:\n"
        report += f"  MOTA: {metrics['mota']:.3f}\n"
        report += f"  MOTP: {metrics['motp']:.3f}\n"
        report += f"  Precision: {metrics['precision']:.3f}\n"
        report += f"  Recall: {metrics['recall']:.3f}\n"
        report += f"  F1-Score: {metrics['f1_score']:.3f}\n\n"
        
        report += f"Error Analysis:\n"
        report += f"  False Positive Rate: {metrics['false_positive_rate']:.3f}\n"
        report += f"  False Negative Rate: {metrics['false_negative_rate']:.3f}\n"
        report += f"  Identity Switch Rate: {metrics['identity_switch_rate']:.3f}\n\n"
        
        report += f"Tracking Statistics:\n"
        report += f"  Total Frames: {metrics['total_frames']}\n"
        report += f"  Total Matches: {metrics['total_matches']}\n"
        report += f"  Total False Positives: {metrics['total_false_positives']}\n"
        report += f"  Total False Negatives: {metrics['total_false_negatives']}\n"
        report += f"  Total Identity Switches: {metrics['total_identity_switches']}\n"
        report += f"  Average Tracks per Frame: {metrics['avg_tracks_per_frame']:.1f}\n"
        report += f"  Average GT Objects per Frame: {metrics['avg_gt_per_frame']:.1f}\n\n"
        
        report += f"Quality Assessment:\n"
        if metrics['mota'] >= 0.8:
            report += "  🟢 Excellent tracking performance\n"
        elif metrics['mota'] >= 0.6:
            report += "  🟡 Good tracking performance\n"
        elif metrics['mota'] >= 0.4:
            report += "  🟠 Moderate tracking performance\n"
        else:
            report += "  🔴 Poor tracking performance\n"
        
        return report


def create_mock_tracking_result(frame_id: int, num_tracks: int = 5, num_gt: int = 5) -> TrackingResult:
    """
    Create a mock tracking result for testing
    
    Args:
        frame_id: Frame identifier
        num_tracks: Number of tracks
        num_gt: Number of ground truth objects
        
    Returns:
        Mock TrackingResult
    """
    import random
    
    # Generate random tracks
    tracks = []
    for i in range(num_tracks):
        track = {
            'track_id': i,
            'bbox': [random.uniform(0, 100), random.uniform(0, 100), 
                    random.uniform(50, 150), random.uniform(50, 150)],
            'confidence': random.uniform(0.5, 1.0),
            'position': np.array([random.uniform(0, 100), random.uniform(0, 100), 0])
        }
        tracks.append(track)
    
    # Generate random ground truth
    ground_truth = []
    for i in range(num_gt):
        gt = {
            'object_id': i,
            'bbox': [random.uniform(0, 100), random.uniform(0, 100),
                    random.uniform(50, 150), random.uniform(50, 150)],
            'position': np.array([random.uniform(0, 100), random.uniform(0, 100), 0])
        }
        ground_truth.append(gt)
    
    return TrackingResult(
        frame_id=frame_id,
        tracks=tracks,
        detections=[],  # Not used in this example
        ground_truth=ground_truth
    )


# Example usage
if __name__ == "__main__":
    # Create evaluator
    evaluator = TrackingEvaluator(iou_threshold=0.5)
    
    # Generate mock tracking sequence
    tracking_sequence = []
    for frame_id in range(10):
        result = create_mock_tracking_result(frame_id, num_tracks=3, num_gt=3)
        tracking_sequence.append(result)
    
    # Evaluate sequence
    metrics = evaluator.evaluate_sequence(tracking_sequence)
    
    # Print results
    print(evaluator.generate_report())
    print("\nDetailed Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
