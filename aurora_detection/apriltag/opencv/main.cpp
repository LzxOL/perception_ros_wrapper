//
// Created by Guo Lintao on 2024/12/24.
//

#include <fstream>
#include <opencv2/imgcodecs.hpp>

#include "apriltag_utils.h"
#include "apriltag_detector.h"


int main(int argc, char** argv) {
  float tag_size = 0.02;
  // Load camera matrix (K) from file (replace with your path)
  cv::Mat K = cv::Mat::eye(3, 3, CV_32F);
  K.at<float>(0,0) = 462.597321;
  K.at<float>(1,1) = 462.470825;
  K.at<float>(0,2) = 320.125702;
  K.at<float>(1,2) = 239.993301;

  // Set up the detector
  ApriltagDetector apriltag_detector("tag25h9,tag36h11");

  // Load image
  std::string current_file_path = __FILE__;
  size_t found = current_file_path.find_last_of("/\\");
  std::string directory = current_file_path.substr(0, found);
  std::string img_path = directory + "/../assets/test.png";
  cv::Mat img = cv::imread(img_path);

  // Detect AprilTags
  std::vector<std::string> slot_ids;
  std::vector<stPose> slot_poses;
  std::vector<stBox2D> slot_dets;
  std::unordered_map<std::string, cv::Mat> tag_poses;
  apriltag_detector.estimatePose(img, K, tag_size, tag_poses, slot_ids, slot_poses, slot_dets);

  size_t n_dets = slot_ids.size();
  for (size_t i =0; i < n_dets; i++) {
    std::cout << "Detected tag: " << slot_ids[i] << std::endl;
    std::cout << "Pose: " << slot_poses[i].to_string() << std::endl;
    std::cout <<"Corners: "<< slot_dets[i].to_string() << std::endl;
  }

  // visualize detections
  cv::Mat vis = img.clone();
  for(const auto& tag_pair : tag_poses){
      draw_3d_bbox(K, tag_size, tag_pair.second, vis);
  }

  size_t count = slot_ids.size();
  for(size_t i=0; i< count; ++i){
      std::string& id = slot_ids[i];
      cv::Mat pose = stPoseToMat(slot_poses[i]);
      cv::Mat det = stBox2DToMat(slot_dets[i]);
      draw_axis(K, tag_size, pose, vis);
      draw_2d_bbox(det, id, vis);
  }
  cv::imwrite("./out.png", vis);
  return 0;
}