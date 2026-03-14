import numpy as np
from loguru import logger
from typing import List, Dict, Any
from .utils import compute_rotation_statistics


class ValidationMetrics:
    """Class to collect and analyze validation metrics across multiple images."""

    def __init__(self):
        self.metrics = []  # List of dict containing per-image metrics
        self.successful_validations = 0
        self.total_images = 0

    def add_measurement(self, device_id: str, translation_error: float, rotation_error: float, image_name: str):
        """Add a validation measurement."""
        self.metrics.append({
            'device_id': device_id,
            'translation_error': translation_error,
            'rotation_error': rotation_error,
            'image_name': image_name
        })
        self.successful_validations += 1

    def add_failed_image(self, image_name: str, reason: str):
        """Record an image where validation could not be performed."""
        self.metrics.append({
            'device_id': None,
            'translation_error': None,
            'rotation_error': None,
            'image_name': image_name,
            'failure_reason': reason
        })

    def increment_total_images(self):
        """Increment total image count."""
        self.total_images += 1

    def compute_statistics(self) -> Dict[str, Any]:
        """Compute comprehensive statistics from all measurements."""
        if self.successful_validations == 0:
            return {
                'success_rate': 0.0,
                'total_images': self.total_images,
                'successful_validations': 0,
                'translation_stats': None,
                'rotation_stats': None
            }

        # Extract successful measurements
        successful_metrics = [
            m for m in self.metrics if m['translation_error'] is not None]

        translation_errors = [m['translation_error']
                              for m in successful_metrics]
        rotation_errors = [m['rotation_error'] for m in successful_metrics]

        # Convert translation errors to mm for better readability
        translation_errors_mm = [e * 1000 for e in translation_errors]

        translation_stats = {
            'mean_mm': np.mean(translation_errors_mm),
            'std_mm': np.std(translation_errors_mm),
            'min_mm': np.min(translation_errors_mm),
            'max_mm': np.max(translation_errors_mm),
            'median_mm': np.median(translation_errors_mm)
        }

        rotation_stats = {
            'mean_deg': np.mean(rotation_errors),
            'std_deg': np.std(rotation_errors),
            'min_deg': np.min(rotation_errors),
            'max_deg': np.max(rotation_errors),
            'median_deg': np.median(rotation_errors)
        }

        return {
            'success_rate': self.successful_validations / self.total_images,
            'total_images': self.total_images,
            'successful_validations': self.successful_validations,
            'translation_stats': translation_stats,
            'rotation_stats': rotation_stats,
            'detailed_metrics': successful_metrics
        }

    def print_summary(self):
        """Print a comprehensive summary of validation results."""
        stats = self.compute_statistics()

        logger.info("VALIDATION RESULTS SUMMARY")

        logger.info(f"Total images processed: {stats['total_images']}")
        logger.info(
            f"Successful validations: {stats['successful_validations']}")
        logger.info(f"Success rate: {stats['success_rate']:.1%}")

        if stats['translation_stats'] is not None:
            t_stats = stats['translation_stats']
            r_stats = stats['rotation_stats']

            logger.info("TRANSLATION ERROR STATISTICS (mm):")
            logger.info(f"  Mean:   {t_stats['mean_mm']:.3f} mm")
            logger.info(f"  Std:    {t_stats['std_mm']:.3f} mm")
            logger.info(f"  Min:    {t_stats['min_mm']:.3f} mm")
            logger.info(f"  Max:    {t_stats['max_mm']:.3f} mm")
            logger.info(f"  Median: {t_stats['median_mm']:.3f} mm")

            logger.info("ROTATION ERROR STATISTICS (degrees):")
            logger.info(f"  Mean:   {r_stats['mean_deg']:.3f}°")
            logger.info(f"  Std:    {r_stats['std_deg']:.3f}°")
            logger.info(f"  Min:    {r_stats['min_deg']:.3f}°")
            logger.info(f"  Max:    {r_stats['max_deg']:.3f}°")
            logger.info(f"  Median: {r_stats['median_deg']:.3f}°")

            # Quality assessment
            logger.info("QUALITY ASSESSMENT:")
            if t_stats['mean_mm'] < 1.0 and r_stats['mean_deg'] < 1.0:
                logger.info("  🟢 EXCELLENT: High precision calibration")
            elif t_stats['mean_mm'] < 3.0 and r_stats['mean_deg'] < 3.0:
                logger.info("  🟡 GOOD: Acceptable calibration quality")
            elif t_stats['mean_mm'] < 5.0 and r_stats['mean_deg'] < 5.0:
                logger.info("  🟠 FAIR: May need improvement")
            else:
                logger.info(
                    "  🔴 POOR: Calibration needs significant improvement")

        # List failed images if any
        failed_metrics = [
            m for m in self.metrics if m['translation_error'] is None]
        logger.info(f"FAILED VALIDATIONS ({len(failed_metrics)} images):")
        # if failed_metrics:
        #     for failed in failed_metrics:
        #         reason = failed.get('failure_reason', 'Unknown')
        #         logger.info(f"  {failed['image_name']}: {reason}")

        # logger.info("=" * 60)


class CalibrationMetrics:
    """Class to collect and analyze calibration metrics for multiple devices."""

    def __init__(self):
        self.device_data = {}  # Dict mapping device_id to list of transformations
        self.total_measurements = 0
        self.total_devices = 0

    def add_device_measurements(self, device_id: str, transformations: List[List[float]]):
        """Add transformation measurements for a device."""
        if device_id not in self.device_data:
            self.device_data[device_id] = []
            self.total_devices += 1

        self.device_data[device_id].extend(transformations)
        self.total_measurements += len(transformations)

    def compute_device_statistics(self, device_id: str) -> Dict[str, Any]:
        """Compute statistics for a specific device."""
        if device_id not in self.device_data or len(self.device_data[device_id]) == 0:
            return {
                'measurement_count': 0,
                'translation_stats': None,
                'rotation_stats': None
            }

        transformations = self.device_data[device_id]
        measurement_count = len(transformations)

        if measurement_count == 1:
            return {
                'measurement_count': measurement_count,
                'translation_stats': None,
                'rotation_stats': None,
                'note': 'Single measurement - no consistency metrics available'
            }

        # Translation statistics
        matrices = [np.array(tf_matrix).reshape(4, 4)
                    for tf_matrix in transformations]
        translations = [matrix[:3, 3] for matrix in matrices]
        translation_std = np.std(translations, axis=0)
        translation_mean_std = np.mean(translation_std)

        # Translation stats in mm for better readability
        translation_std_mm = translation_std * 1000
        translation_mean_std_mm = translation_mean_std * 1000

        # Rotation statistics using BOP metrics
        rotation_stats = compute_rotation_statistics(transformations)

        return {
            'measurement_count': measurement_count,
            'translation_stats': {
                'std_dev_xyz_mm': translation_std_mm.tolist(),
                'mean_std_dev_mm': translation_mean_std_mm,
                'std_dev_xyz_m': translation_std.tolist(),
                'mean_std_dev_m': translation_mean_std
            },
            'rotation_stats': rotation_stats
        }

    def compute_overall_statistics(self) -> Dict[str, Any]:
        """Compute overall calibration statistics across all devices."""
        if not self.device_data:
            return {
                'total_devices': 0,
                'total_measurements': 0,
                'device_stats': {},
                'overall_quality': 'No data'
            }

        device_stats = {}
        quality_scores = []

        for device_id in self.device_data.keys():
            device_stats[device_id] = self.compute_device_statistics(device_id)

            # Calculate quality score for overall assessment
            stats = device_stats[device_id]
            if stats['translation_stats'] and stats['rotation_stats']:
                # Lower std = higher quality
                t_quality = 1.0 / \
                    (1.0 + stats['translation_stats']['mean_std_dev_mm'])
                # Lower error = higher quality
                r_quality = 1.0 / \
                    (1.0 + stats['rotation_stats']['rotation_mean_error_deg'])
                combined_quality = (t_quality + r_quality) / 2.0
                quality_scores.append(combined_quality)

        # Overall quality assessment
        if quality_scores:
            avg_quality = np.mean(quality_scores)
            if avg_quality > 0.8:
                overall_quality = "🟢 EXCELLENT"
            elif avg_quality > 0.6:
                overall_quality = "🟡 GOOD"
            elif avg_quality > 0.4:
                overall_quality = "🟠 FAIR"
            else:
                overall_quality = "🔴 POOR"
        else:
            overall_quality = "❓ INSUFFICIENT DATA"

        return {
            'total_devices': self.total_devices,
            'total_measurements': self.total_measurements,
            'device_stats': device_stats,
            'overall_quality': overall_quality,
            'average_quality_score': np.mean(quality_scores) if quality_scores else 0.0
        }

    def print_summary(self):
        """Print a comprehensive summary of calibration results."""
        overall_stats = self.compute_overall_statistics()

        logger.info("CALIBRATION RESULTS SUMMARY")

        logger.info(
            f"Total devices calibrated: {overall_stats['total_devices']}")
        logger.info(
            f"Total measurements collected: {overall_stats['total_measurements']}")
        logger.info(f"Overall quality: {overall_stats['overall_quality']}")

        if overall_stats['average_quality_score'] > 0:
            logger.info(
                f"Average quality score: {overall_stats['average_quality_score']:.3f}")

        logger.info("PER-DEVICE STATISTICS:")

        for device_id, stats in overall_stats['device_stats'].items():
            logger.info(
                f"{device_id}: {stats['measurement_count']} measurements")

            if 'note' in stats:
                logger.info(f"  {stats['note']}")
            elif stats['translation_stats'] and stats['rotation_stats']:
                t_stats = stats['translation_stats']
                r_stats = stats['rotation_stats']

                logger.info(
                    f"  Translation consistency (avg std): {t_stats['mean_std_dev_mm']:.3f}mm")
                logger.info(f"  Rotation consistency (BOP metrics):")
                logger.info(
                    f"    Mean error: {r_stats['rotation_mean_error_deg']:.3f}°")
                logger.info(
                    f"    Max error: {r_stats['rotation_max_error_deg']:.3f}°")
                logger.info(
                    f"    Std dev of errors: {r_stats['rotation_std_deg']:.3f}°")

                # Individual quality assessment
                if t_stats['mean_std_dev_mm'] < 1.0 and r_stats['rotation_mean_error_deg'] < 1.0:
                    quality = "🟢 EXCELLENT"
                elif t_stats['mean_std_dev_mm'] < 3.0 and r_stats['rotation_mean_error_deg'] < 3.0:
                    quality = "🟡 GOOD"
                elif t_stats['mean_std_dev_mm'] < 5.0 and r_stats['rotation_mean_error_deg'] < 5.0:
                    quality = "🟠 FAIR"
                else:
                    quality = "🔴 POOR"

                logger.info(f"  Quality: {quality}")

        # logger.info("\n" + "=" * 60)
