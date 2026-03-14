//
// Created by Guo Lintao on 2024/12/24.
//


#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "pose.h"
#include "apriltag_family.h"
#include "apriltag_detector.h"
#include "apriltag_mat.h"
#include "apriltag_utils.h"



ApriltagDetector::ApriltagDetector() : ApriltagDetector("tag25h9,tag36h11"){}

ApriltagDetector::ApriltagDetector(const std::string& tag_families){
  detector = apriltag_detector_create();
  auto tfs = splitString(tag_families, ',');
  for(const auto& tf:tfs){
    apriltag_family_t *tf_ptr = apriltag_family_create(tf.c_str());
    apriltag_detector_add_family(detector, tf_ptr);
    tag_family_ptrs.emplace_back(tf_ptr);
  }

}

ApriltagDetector::~ApriltagDetector() {
  apriltag_detector_destroy(detector);
  for(auto tf_ptr:tag_family_ptrs){
    apriltag_family_destroy(tf_ptr);
  }

}

bool ApriltagDetector::estimatePose(const cv::Mat &img, const cv::Mat &K, const float &tag_size, std::unordered_map<std::string, cv::Mat>& tag_poses,
                              std::vector<std::string> &slot_ids, std::vector<stPose> &slot_poses, std::vector<stBox2D> &slot_dets) {
  float fx = K.at<float>(0,0);
  float fy = K.at<float>(1, 1);
  float cx = K.at<float>(0,2);
  float cy = K.at<float>(1, 2);
  float z_sign = 1.0;
  cv::Mat gray_img;
  if (img.channels() == 3) {
    cv::cvtColor(img, gray_img, cv::COLOR_BGR2GRAY);
  } else {
    gray_img = img;
  }

  image_u8_t* im8 = cv2im8_copy(gray_img);
  zarray_t* detections = apriltag_detector_detect(detector, im8);

  for (int i = 0; i < zarray_size(detections); i++) {
    apriltag_detection_t* det;
    zarray_get(detections, i, &det);
    const int tag_id = det->id;
    std::string id = std::string(det->family->name) + "_" + std::to_string(tag_id);
    matd_t *H = det->H;
    double init_error = 0.0;
    double final_error = 0.0;
    matd_t *pose = pose_from_homography(H, fx, fy ,cx, cy, tag_size, z_sign, det->p,
        &init_error, &final_error);

    auto p = cv::Mat(pose->nrows, pose->ncols, CV_64F, pose->data);
    cv::Mat p_32f;
    p.convertTo(p_32f, CV_32F);
    tag_poses[id] = p_32f;
  }
  zarray_destroy(detections);

  bool ret = getSlotPose(tag_poses, K, slot_ids, slot_poses, slot_dets);
  return ret;
}


void ApriltagDetector::mergeSlotPose(const std::unordered_map<std::string, std::vector<cv::Mat>> &poses, const std::unordered_map<std::string, std::vector<cv::Mat>> &dets,
                                            std::vector<std::string> &slot_ids, std::vector<cv::Mat> &slot_poses, std::vector<cv::Mat> &slot_dets) {
  for (const auto& slot_pair : dets) {
    const std::string& slot_id = slot_pair.first;
    const std::vector<cv::Mat>& o_dets = slot_pair.second;
    const std::vector<cv::Mat>& o_poses = poses.at(slot_id);

    slot_ids.push_back(slot_id);
    if (o_dets.size() == 1) {
      slot_poses.push_back(o_poses.front());
      slot_dets.push_back(o_dets.front());
    } else if (o_dets.size() == 2) {
      cv::Mat center0 = cv::Mat::zeros(1, 2, CV_32F);
      cv::Mat center1 = cv::Mat::zeros(1, 2, CV_32F);
      cv::reduce(o_dets[0], center0, 0, cv::REDUCE_AVG);
      cv::reduce(o_dets[1], center1, 0, cv::REDUCE_AVG);

      // Check if the distance between centers is below threshold
      float dist = static_cast<float>(cv::norm(center0 - center1));
      if (dist < MIN_DIST_THRESHOLD) {
        cv::Mat new_det = (o_dets[0] + o_dets[1]) / 2.0;
        cv::Mat new_pose = (o_poses[0] + o_poses[1]) / 2.0;
        slot_poses.push_back(new_pose);
        slot_dets.push_back(new_det);
      } else {
        slot_poses.push_back(o_poses[0]);
        slot_dets.push_back(o_dets[0]);
      }
    }
  }
}


bool ApriltagDetector::getSlotPose(const std::unordered_map<std::string, cv::Mat> &tag_poses, const cv::Mat &K, std::vector<std::string> &slot_ids, std::vector<stPose> &slot_poses, std::vector<stBox2D> &slot_dets) {
  std::unordered_map<std::string, std::vector<cv::Mat>> dets;
  std::unordered_map<std::string, std::vector<cv::Mat>> poses;
  std::vector<cv::Mat> merged_poses;
  std::vector<cv::Mat> merged_dets;
  if(tag_poses.empty()){
    return false;
  }

  cv::Mat dcoeffs = cv::Mat::zeros(5, 1, CV_32F);

  for (const auto&[id, pose] : tag_poses) {
    // Parse the tag family and ID
    size_t delimiter_pos = id.find('_');
    std::string tag_family = id.substr(0, delimiter_pos);
    int tag_id = std::stoi(id.substr(delimiter_pos + 1));

    // Check if the tag family is in the slot families
    if (SLOT_FAMILIES.find(tag_family) == SLOT_FAMILIES.end()) {
      continue;
    }

    bool is_left = (tag_id % 2 == 0);
    std::string slot_id = std::to_string(tag_id / 2);
    if (tag_family == "tag25h9"){
        std::string button_str = ("b_" + slot_id);
        std::string tray_str = ("t_" + slot_id);
        cv::Mat button_projected_points;
        cv::Mat tray_projected_points;
        getProjectionPoints(BUTTON, pose, K, dcoeffs, button_projected_points);
        getProjectionPoints(TRAY_SLOT, pose, K, dcoeffs, tray_projected_points);
        dets[button_str].emplace_back(button_projected_points);
        dets[tray_str].emplace_back(tray_projected_points);

        cv::Mat tf_button = cv::Mat::eye(4, 4, CV_32F);
        BUTTON_CENTER.copyTo(tf_button(cv::Rect(3, 0, BUTTON_CENTER.cols, BUTTON_CENTER.rows)));
        poses[button_str].emplace_back(pose*tf_button);

        cv::Mat tf_tray = cv::Mat::eye(4, 4, CV_32F);
        TRAY_CENTER.copyTo(tf_tray(cv::Rect(3, 0, TRAY_CENTER.cols, TRAY_CENTER.rows)));
        poses[tray_str].emplace_back(pose*tf_tray);
    }
    else{
        std::string slot_str = ("s_" + slot_id);
        const cv::Mat& corners = is_left ? LEFT_SLOT : RIGHT_SLOT;
        cv::Mat projected_points;
        getProjectionPoints(corners, pose, K, dcoeffs, projected_points);
        dets[slot_str].push_back((projected_points));

        const cv::Mat& center = is_left ? LEFT_SLOT_CENTER : RIGHT_SLOT_CENTER;
        cv::Mat tf = cv::Mat::eye(4, 4, CV_32F);
        center.copyTo(tf(cv::Rect(3,0, center.cols, center.rows)));
        poses[slot_str].emplace_back(pose * tf);
    }
  }
  mergeSlotPose(poses, dets, slot_ids, merged_poses, merged_dets);

  // convert to predefined data format
  for(const auto& pose : merged_poses){
    cv::Mat tvec = pose(cv::Range(0, 3), cv::Range(3, 4));
    cv::Mat rot = pose(cv::Range(0, 3), cv::Range(0, 3));
    auto t = stTranslation(tvec.at<float>(0,0), tvec.at<float>(1, 0), tvec.at<float>(2, 0));
    auto r = rotationMatrixToQuaternion(rot);
    slot_poses.emplace_back(t, r);
  }
  for(const auto& det : merged_dets){
    auto top_left = stPoint2D(det.at<float>(0,0), det.at<float>(0, 1));
    auto top_right = stPoint2D(det.at<float>(1,0), det.at<float>(1, 1));
    auto bot_right = stPoint2D(det.at<float>(2,0), det.at<float>(2, 1));
    auto bot_left = stPoint2D(det.at<float>(3,0), det.at<float>(3, 1));
    auto box2D = stBox2D(top_left, top_right, bot_left, bot_right);
    slot_dets.emplace_back(box2D);
  }
  return !slot_dets.empty();
}