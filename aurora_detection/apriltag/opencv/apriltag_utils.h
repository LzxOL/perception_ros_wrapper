//
// Created by Guo Lintao on 2024/12/25.
//

#ifndef APRILTAG_UTILS_H_
#define APRILTAG_UTILS_H_
#include <vector>
#include <string>
#include <opencv2/core/core.hpp>

#include "apriltag_define.h"

std::vector<std::string> splitString(const std::string& str, char delimiter);

// get projected points based on tag pose
void getProjectionPoints(const cv::Mat& input_3d_points, const cv::Mat& pose, const cv::Mat& K, const cv::Mat& dcoeffs, cv::Mat& projected_points);
// convert quaternion to rot matrix
cv::Mat quaternionToRotationMatrix(const stRotation& pose);
// convert rot matrix to quaternion
stRotation rotationMatrixToQuaternion(const cv::Mat& rot);
// convert stPose to 4x4 cv::Mat
cv::Mat stPoseToMat(const stPose&);
// convert stBox2D to 4x2 cv::Mat
cv::Mat stBox2DToMat(const stBox2D&);

// functions for visualization
void draw_axis(const cv::Mat& K, float tag_size, const cv::Mat& pose, cv::Mat& vis);
void draw_2d_bbox(const cv::Mat&, const std::string& text, cv::Mat& vis);
void draw_3d_bbox(const cv::Mat&, float tag_size, const cv::Mat& pose, cv::Mat& vis);
#endif  // APRILTAG_UTILS_H_
