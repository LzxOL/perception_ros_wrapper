//
// Created by Guo Lintao on 2024/12/25.
//
#include <cmath>
#include <sstream>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "apriltag_define.h"
#include "apriltag_utils.h"

std::vector<std::string> splitString(const std::string& str, char delimiter) {
  std::vector<std::string> tokens;
  std::string token;
  std::istringstream tokenStream(str);

  // Split string using delimiter
  while (std::getline(tokenStream, token, delimiter)) {
    tokens.push_back(token);
  }

  return tokens;
}

void getProjectionPoints(const cv::Mat& input_3d_points, const cv::Mat& pose, const cv::Mat& K, const cv::Mat& dcoeffs, cv::Mat& projected_points) {
  // Extract rotation vector (rvec) and translation vector (tvec) from pose
  cv::Mat rvec(3, 1, CV_32F);
  cv::Rodrigues(pose(cv::Range(0, 3), cv::Range(0, 3)), rvec); // Convert rotation matrix to rotation vector
  cv::Mat tvec = pose(cv::Range(0, 3), cv::Range(3, 4)); // Translation vector

  // Project the points
  cv::projectPoints(input_3d_points, rvec, tvec, K, dcoeffs, projected_points);
}


cv::Mat quaternionToRotationMatrix(const stRotation& q) {
  float w = q.w, x = q.x, y = q.y, z = q.z;

  // Rotation matrix calculation from quaternion
  cv::Mat R = (cv::Mat_<float>(3, 3) <<
                   1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
               2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
               2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)
  );

  return R;
}

stRotation rotationMatrixToQuaternion(const cv::Mat& R){
    float trace = R.at<float>(0, 0) + R.at<float>(1, 1) + R.at<float>(2, 2);
    float w, x, y, z;

    if (trace > 0) {
      float s = 0.5f / std::sqrt(trace + 1.0f);
      w = 0.25f / s;
      x = (R.at<float>(2, 1) - R.at<float>(1, 2)) * s;
      y = (R.at<float>(0, 2) - R.at<float>(2, 0)) * s;
      z = (R.at<float>(1, 0) - R.at<float>(0, 1)) * s;
    } else {
      if (R.at<float>(0, 0) > R.at<float>(1, 1) && R.at<float>(0, 0) > R.at<float>(2, 2)) {
        float s = 2.0f * std::sqrt(1.0f + R.at<float>(0, 0) - R.at<float>(1, 1) - R.at<float>(2, 2));
        w = (R.at<float>(2, 1) - R.at<float>(1, 2)) / s;
        x = 0.25f * s;
        y = (R.at<float>(0, 1) + R.at<float>(1, 0)) / s;
        z = (R.at<float>(0, 2) + R.at<float>(2, 0)) / s;
      } else if (R.at<float>(1, 1) > R.at<float>(2, 2)) {
        float s = 2.0f * std::sqrt(1.0f + R.at<float>(1, 1) - R.at<float>(0, 0) - R.at<float>(2, 2));
        w = (R.at<float>(0, 2) - R.at<float>(2, 0)) / s;
        x = (R.at<float>(0, 1) + R.at<float>(1, 0)) / s;
        y = 0.25f * s;
        z = (R.at<float>(1, 2) + R.at<float>(2, 1)) / s;
      } else {
        float s = 2.0f * std::sqrt(1.0f + R.at<float>(2, 2) - R.at<float>(0, 0) - R.at<float>(1, 1));
        w = (R.at<float>(1, 0) - R.at<float>(0, 1)) / s;
        x = (R.at<float>(0, 2) + R.at<float>(2, 0)) / s;
        y = (R.at<float>(1, 2) + R.at<float>(2, 1)) / s;
        z = 0.25f * s;
      }
    }

    auto q = stRotation(w ,x,y,z);
    return q;
  }

 cv::Mat stPoseToMat(const stPose& pose) {
    cv::Mat m = cv::Mat::eye(4,4,CV_32F);
    const cv::Mat rot = quaternionToRotationMatrix(pose.rotation);
    const cv::Mat t = (cv::Mat_<float>(3,1)<<pose.translation.x, pose.translation.y, pose.translation.z);
    rot.copyTo(m(cv::Rect(0, 0, rot.cols, rot.rows)));
    t.copyTo(m(cv::Rect(3, 0, t.cols, t.rows)));
    return m;
 }

cv::Mat stBox2DToMat(const stBox2D& box2d){
    cv::Mat m = cv::Mat::zeros(4, 2, CV_32F);
    m.at<float>(0,0) = box2d.topLeft.x;
    m.at<float>(0, 1) = box2d.topLeft.y;
    m.at<float>(1,0) = box2d.topRight.x;
    m.at<float>( 1, 1) = box2d.topRight.y;
    m.at<float>(2,0) = box2d.bottomRight.x;
    m.at<float>(2, 1) = box2d.bottomRight.y;
    m.at<float>(3,0) = box2d.bottomLeft.x;
    m.at<float>( 3, 1) = box2d.bottomLeft.y;
    return m;
}

// functions for visualization
void draw_axis(const cv::Mat& K, const float tag_size, const cv::Mat& pose, cv::Mat& vis) {

    cv::Mat dcoeffs = cv::Mat::zeros(5, 1, CV_32F);
  // 3D points representing axis
  cv::Mat input_3d_points = (cv::Mat_<float>(4,3) << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0 , 0, 1);
  // Scale the points by tag_size
  input_3d_points *= (0.5*tag_size);

  // Project the 3D points to 2D
  cv::Mat projected_mat;
  getProjectionPoints(input_3d_points, pose, K, dcoeffs, projected_mat);
  std::vector<cv::Point2f> points(4);
  for(int r = 0; r < projected_mat.rows; ++r){
      points[r] = {projected_mat.at<float>(r, 0), projected_mat.at<float>(r , 1)};
  }

  // Axis to be drawn (X -> Red, Y -> Green, Z -> Blue)
  const std::vector<std::pair<int, int>> axis = { {0, 1}, {0, 2}, {0, 3} };
  const std::vector<cv::Scalar> colors = { cv::Scalar(255, 0, 0), cv::Scalar(0, 255, 0), cv::Scalar(0, 0, 255) };

  // Draw arrows for each axis
  for (size_t i = 0; i < axis.size(); ++i) {
    const int start = axis[i].first;
    const int end = axis[i].second;
    cv::arrowedLine(vis, points[start], points[end], colors[i], 1, cv::LINE_AA, 0, 0.1);
  }
}

// Function to draw the 3D bounding box
void draw_3d_bbox(const cv::Mat& K, float tag_size, const cv::Mat& pose, cv::Mat& vis) {
  // Default distortion coefficients
  cv::Mat dcoeffs =  cv::Mat::zeros(5, 1, CV_32F);

  // 3D points representing the 3D bounding box
  cv::Mat input_3d_points = (cv::Mat_<float>(8,3) <<
          -1, -1, 0,
          1, -1, 0,
          1, 1, 0,
          -1, 1, 0,
          -1, -1, -2,
          1, -1, -2,
          1, 1, -2,
          -1, 1,-2);
  input_3d_points *= (0.5*tag_size);
  // Define the edges of the 3D bounding box
  std::vector<std::pair<int, int>> edges = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
      {4, 5}, {5, 6}, {6, 7}, {7, 4}
  };

  // Project the 3D points to 2D
  cv::Mat projected_points;
  getProjectionPoints(input_3d_points, pose, K, dcoeffs, projected_points);

  std::vector<cv::Point2i> points(8);
  for(int r = 0; r < projected_points.rows; ++r){
      points[r] = {static_cast<int>(projected_points.at<float>(r, 0)), static_cast<int>(projected_points.at<float>(r, 1))};
  }

  // Colors for the edges (Red, Green, Blue)
  const std::vector<cv::Scalar> colors = { cv::Scalar(255, 0, 0), cv::Scalar(0, 255, 0), cv::Scalar(0, 0, 255) };

  // Draw the bounding box edges
  for (const auto&[fst, snd] : edges) {
    // Get the color based on the points
    cv::Scalar color = (input_3d_points.at<float>(fst, 0) != input_3d_points.at<float>(snd, 0)) ? colors[0] :
                       input_3d_points.at<float>(fst, 1) != input_3d_points.at<float>(snd, 1) ? colors[1] : colors[2];

    cv::line(vis, points[fst], points[snd], color, 1, cv::LINE_AA);
  }
}

void draw_2d_bbox(const cv::Mat& corners, const std::string& text, cv::Mat& img) {
  const cv::Scalar color = cv::Scalar(255, 255, 0);
  // Define edges for drawing the bounding box (0-1, 1-2, 2-3, 3-0)
  std::vector<std::pair<int, int>> edges = { {0, 1}, {1, 2}, {2, 3}, {3, 0} };

  cv::Mat center = cv::Mat::zeros(1, 2, CV_32F);
  cv::reduce(corners, center, 0, cv::REDUCE_AVG);

  // Draw text at the center of the bounding box, if provided
  if (!text.empty()) {
    cv::putText(img, text, cv::Point2i(static_cast<int>(center.at<float>(0, 0)), static_cast<int>(center.at<float>(0, 1))),  cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv::LINE_AA);
  }

  // Draw lines for the bounding box
  for (const auto&[fst, snd] : edges) {
      const cv::Point2i start = {static_cast<int>(corners.at<float>(fst, 0)), static_cast<int>(corners.at<float>(fst, 1))};
      const cv::Point2i end = {static_cast<int>(corners.at<float>(snd, 0)), static_cast<int>(corners.at<float>(snd, 1))};
    cv::line(img, start, end, color, 2, cv::LINE_AA);
  }

}