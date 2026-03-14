//
// Created by Guo Lintao on 2024/12/24.
//

#ifndef APRILTAG_DEFINE_H_
#define APRILTAG_DEFINE_H_
#include <opencv2/core/core.hpp>
#include <array>
#include <unordered_set>
#include <string>
static constexpr float MIN_DIST_THRESHOLD = 10.0;
static constexpr float Y = 0.0875;
static constexpr float X = 0.1295;
static constexpr float Y_OFFSET = 0.04475;
static constexpr float X_OFFSET = 0.012;

const static cv::Mat LEFT_SLOT = (cv::Mat_<float>(4, 3) <<
        X_OFFSET, -Y_OFFSET, 0,
        X_OFFSET + X, -Y_OFFSET, 0,
        X_OFFSET + X, -Y_OFFSET + Y, 0,
        X_OFFSET, -Y_OFFSET + Y, 0);
const static cv::Mat RIGHT_SLOT = (cv::Mat_<float>(4, 3) <<
        -X_OFFSET - X, -Y_OFFSET, 0,
        -X_OFFSET, -Y_OFFSET, 0,
        -X_OFFSET, -Y_OFFSET + Y, 0,
        -X_OFFSET - X, -Y_OFFSET + Y, 0);
const static cv::Mat LEFT_SLOT_CENTER = (cv::Mat_<float>(3, 1) << X_OFFSET + X*0.5, -Y_OFFSET + Y*0.5, 0);
const static cv::Mat RIGHT_SLOT_CENTER = (cv::Mat_<float>(3,1)<< -X_OFFSET - X*0.5, -Y_OFFSET + Y*0.5, 0);

const static cv::Mat TRAY_SLOT = (cv::Mat_<float>(4,3) <<
        0, 0, 0,
        X, 0, 0,
        X, Y, 0,
        0, Y, 0);
const static cv::Mat TRAY_CENTER = (cv::Mat_<float>(3, 1) << X*0.5, Y*0.5, 0);


const static cv::Mat BUTTON = (cv::Mat_<float>(4,3) <<
        0, 0, 0,
        X, 0, 0,
        X, Y, 0,
        0, Y, 0);

const static cv::Mat BUTTON_CENTER = (cv::Mat_<float>(3, 1) << X*0.5, Y*0.5, 0);

const std::unordered_set<std::string> SLOT_FAMILIES={"tag25h9", "tag36h11"};

struct stPoint2D{
  float x;
  float y;
  stPoint2D(float x_, float y_) : x(x_),y(y_){}
  stPoint2D() : stPoint2D(0.0f, 0.0f){}
  std::string to_string() const{
    return "x: " + std::to_string(x) + " y: " + std::to_string(y);
  }
};

struct stBox2D{
  stPoint2D topLeft;
  stPoint2D topRight;
  stPoint2D bottomLeft;
  stPoint2D bottomRight;
  stBox2D(stPoint2D topLeft_, stPoint2D topRight_, stPoint2D bottomLeft_, stPoint2D bottomRight_){
    topLeft = topLeft_;
    topRight = topRight_;
    bottomLeft = bottomLeft_;
    bottomRight = bottomRight_;
  }
  stBox2D(): stBox2D(stPoint2D(), stPoint2D(), stPoint2D(), stPoint2D()){};
  std::string to_string() const{
    return "TopLeft: " + topLeft.to_string() + " TopRight: " + topRight.to_string() + " BotLeft: " + bottomLeft.to_string() + " BotRight: " + bottomRight.to_string();
  }
};

struct stTranslation{
  float x;
  float y;
  float z;
  stTranslation(float x_, float y_, float z_): x{x_}, y{y_}, z{z_}{}
  stTranslation(): stTranslation(0.f, 0.f, 0.f){}
  std::string to_string() const{
    return "x: " + std::to_string(x) + " y: " + std::to_string(y) + " z: " + std::to_string(z);
  }
};

struct stRotation{
  float w;
  float x;
  float y;
  float z;
  stRotation(float w_, float x_, float y_, float z_): w{w_}, x{x_}, y{y_}, z{z_}{}
  stRotation(): stRotation(0.f, 0.f,0.f,0.f){}
  std::string to_string() const{
    return "w: " + std::to_string(w) + " x: " + std::to_string(x) + " y:" + std::to_string(y) + " z:" + std::to_string(z);
  }
};

struct stPose{
  stTranslation translation;
  stRotation rotation;
  stPose(stTranslation t, stRotation r):translation{t}, rotation{r}{}
  stPose(): stPose(stTranslation(), stRotation()){}
  std::string to_string() const{
    return "translation: " + translation.to_string() + " rotation: " + rotation.to_string();
  }
};

#endif  // APRILTAG_DEFINE_H_
