//
// Created by wjr on 2026/11/27.
//

#ifndef DX_LOCALIZATION_TYPES_HPP
#define DX_LOCALIZATION_TYPES_HPP

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/Pose.h>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <Eigen/Geometry>

#include "cloud_handle.hpp"

namespace dx_localization
{
  enum class LocalizationStatus
  {
    Initializing,
    Normal,
    ObsDegraded,
    Suspect,
    Lost,
  };

  enum class FrontendLifecycleStatus
  {
    Active,
    Suspended,
    AwaitingFreshFrames,
    FreshFramesReady,
  };

  struct FrontendSessionSnapshot
  {
    FrontendLifecycleStatus status = FrontendLifecycleStatus::Active;
    std::uint64_t generation = 0;
    bool reset_applied = false;
    bool relocalization_requested = false;
    bool relocalization_done = false;
    bool relocalization_success = false;
  };

  struct LocalizationState
  {
    LocalizationStatus status = LocalizationStatus::Initializing;
    int conflict_streak = 0;
    int suspect_failures = 0;
    int recovery_attempts = 0;
    double next_recovery_time = 0.0;
    std::optional<Eigen::Matrix4d> trusted_pose{};

    void resetTrackingCounters()
    {
      conflict_streak = 0;
      suspect_failures = 0;
      recovery_attempts = 0;
    }
  };

  struct PriorMapFrame {
    Eigen::Isometry3d pose;
    Eigen::MatrixXd descriptor;
    pcl::PointCloud<pcl::PointXYZI> local_map;
  };

  struct FrontendFrame
  {
    ros::Time timestamp{};
    std::uint64_t epoch = 0;
    geometry_msgs::Pose camera_init2body{};
    nav_msgs::Odometry odometry{};
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_ptr{new pcl::PointCloud<pcl::PointXYZI>};
  };

  struct OdomSample {
    ros::Time timestamp{};
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    std::string frame_id{};
  };

  struct ScanContextCandidate {
    int index = -1;
    double yaw = 0.0;
    double distance = 0.0;
  };

  struct RegistrationQuality {
    bool ok = false;
    double inlier_ratio = 0.0;
    double rmse = 0.0;
    double min_eigenvalue = 0.0;
    double condition = 0.0;
  };

  struct Keyframe {
    int index = -1;
    std::uint64_t epoch = 0;
    double timestamp = 0.0;
    Eigen::Matrix4d odom_pose = Eigen::Matrix4d::Identity();       // 原始 T_odom_sensor
    Eigen::Matrix4d optimized_pose = Eigen::Matrix4d::Identity();  // 图优化后的 T_map_sensor
    CloudHandle cloud;
  };
}

#endif //DX_LOCALIZATION_TYPES_HPP
