//
// Created by Guo Lintao on 2024/12/24.
//

#ifndef APRILTAG_DETECTOR_H_
#define APRILTAG_DETECTOR_H_
#include <string>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <opencv2/core/core.hpp>
#include "apriltag.h"

#include "apriltag_define.h"

class ApriltagDetector {
 public:
  ApriltagDetector();
  explicit ApriltagDetector(const std::string& tag_families="tag25h9");
  virtual ~ApriltagDetector();

  // Detect Apriltags in an image and return their poses
  bool estimatePose(const cv::Mat&, const cv::Mat&, const float&, std::unordered_map<std::string, cv::Mat>& tag_poses,
                          std::vector<std::string>&, std::vector<stPose>&, std::vector<stBox2D>&);

  // merge slots
  void mergeSlotPose(const std::unordered_map<std::string, std::vector<cv::Mat>>&, const std::unordered_map<std::string, std::vector<cv::Mat>>&, std::vector<std::string>&, std::vector<cv::Mat>&, std::vector<cv::Mat>&);

  // get slot pos
  bool getSlotPose(const std::unordered_map<std::string, cv::Mat>&, const cv::Mat&, std::vector<std::string>&, std::vector<stPose>&, std::vector<stBox2D>&);

  ApriltagDetector(const ApriltagDetector&) = delete;
  ApriltagDetector& operator=(const ApriltagDetector&) = delete;

 private:
  apriltag_detector_t* detector;
  std::vector<apriltag_family_t *> tag_family_ptrs;
};

#endif  // APRILTAG_DETECTOR_H_
