//
// Created by root on 2026/12/20.
//

#include "manager/frontend_manager.hpp"

#include <pcl/common/transforms.h>
#include <pcl/filters/crop_box.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <visualization_msgs/Marker.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <vector>

namespace dx_localization
{
  FrontendFramesManager::FrontendFramesManager(ros::NodeHandle& local_nh, ConfigServer& config_server,
                                               const tf2_ros::Buffer& tf_buffer)
    : local_nh_(local_nh),
      config_server_(config_server),
      tf_buffer_(tf_buffer),
      history_frame_num_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/history_frame_num", 10)))),
      odom_history_num_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/odom_history_num", 200)))),
      tracking_frame_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/tracking_frame", 5))))
  {
    cropbox_enable_ = config_server_.get<bool>("cropbox/enable", true);
    cropbox_negative_ = config_server_.get<bool>("cropbox/negative", true);
    cropbox_frame_ = config_server_.get<std::string>("cropbox/frame", "");
    if (cropbox_frame_.empty())
    {
      cropbox_frame_ = config_server_.get<std::string>("ros/base_frame", "base_link");
    }
    cloud_frame_ = config_server_.get<std::string>("ros/cloud_frame", "body");
    cropbox_min_x_ = config_server_.get<double>("cropbox/min_x", -0.6);
    cropbox_max_x_ = config_server_.get<double>("cropbox/max_x", 0.6);
    cropbox_min_y_ = config_server_.get<double>("cropbox/min_y", -0.6);
    cropbox_max_y_ = config_server_.get<double>("cropbox/max_y", 0.6);
    cropbox_min_z_ = config_server_.get<double>("cropbox/min_z", -0.3);
    cropbox_max_z_ = config_server_.get<double>("cropbox/max_z", 1.8);
    cropbox_tf_timeout_ = config_server_.get<double>("gicp/tf_timeout", 0.1);
    cropbox_marker_pub_ = local_nh_.advertise<visualization_msgs::Marker>("/localization/cropbox_marker", 1);
  }

  geometry_msgs::Pose FrontendFramesManager::matrixToPose(const Eigen::Matrix4d& matrix)
  {
    Eigen::Quaterniond rotation(matrix.block<3, 3>(0, 0));
    rotation.normalize();

    geometry_msgs::Pose pose;
    pose.position.x = matrix(0, 3);
    pose.position.y = matrix(1, 3);
    pose.position.z = matrix(2, 3);
    pose.orientation.x = rotation.x();
    pose.orientation.y = rotation.y();
    pose.orientation.z = rotation.z();
    pose.orientation.w = rotation.w();
    return pose;
  }

  bool FrontendFramesManager::submitOdometry(const nav_msgs::Odometry& odometry)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const ros::Time stamp = odometry.header.stamp;
    if (!std::isfinite(stamp.toSec()))
    {
      return false;
    }
    const auto matrix = poseToMatrix(odometry.pose.pose);
    if (!matrix)
    {
      return false;
    }
    if (!odom_frames_.empty() && stamp.toSec() + 1.0e-3 < odom_frames_.back().timestamp.toSec())
    {
      odom_frames_.clear();
    }
    odom_frames_.push_back(OdomSample{stamp, *matrix, odometry.header.frame_id});
    while (odom_frames_.size() > odom_history_num_)
    {
      odom_frames_.pop_front();
    }
    return true;
  }

  std::optional<FrontendFrame> FrontendFramesManager::submitCloud(const ros::Time& stamp,
                                                                  const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                                                  const double tolerance_seconds)
  {
    if (!cloud || cloud->empty() || !std::isfinite(stamp.toSec()))
    {
      return std::nullopt;
    }
    const auto pose = poseAt(stamp.toSec(), tolerance_seconds);
    if (!pose)
    {
      return std::nullopt;
    }
    pcl::PointCloud<pcl::PointXYZI>::Ptr body_cloud(new pcl::PointCloud<pcl::PointXYZI>());
    pcl::transformPointCloud(*cloud, *body_cloud, pose->inverse().cast<float>());
    if (body_cloud->empty())
    {
      return std::nullopt;
    }

    if (cropbox_min_x_ >= cropbox_max_x_ || cropbox_min_y_ >= cropbox_max_y_ ||
        cropbox_min_z_ >= cropbox_max_z_)
    {
      ROS_WARN_THROTTLE(1.0, "Invalid cropbox bounds");
    }
    else
    {
      Eigen::Affine3f crop_transform = Eigen::Affine3f::Identity();
      bool can_transform = true;
      if (cropbox_frame_ != cloud_frame_)
      {
        try
        {
          const geometry_msgs::TransformStamped transform =
            tf_buffer_.lookupTransform(cropbox_frame_, cloud_frame_, stamp,
                                       ros::Duration(cropbox_tf_timeout_));
          const auto& translation = transform.transform.translation;
          const auto& rotation = transform.transform.rotation;
          Eigen::Quaternionf quaternion(rotation.w, rotation.x, rotation.y, rotation.z);
          quaternion.normalize();
          crop_transform.linear() = quaternion.toRotationMatrix();
          crop_transform.translation() = Eigen::Vector3f(translation.x, translation.y, translation.z);
        }
        catch (const tf2::TransformException& ex)
        {
          ROS_WARN_THROTTLE(1.0, "Failed to lookup cropbox transform %s -> %s: %s",
                            cropbox_frame_.c_str(), cloud_frame_.c_str(), ex.what());
          can_transform = false;
        }
      }

      if (can_transform)
      {
        if (cropbox_marker_pub_.getNumSubscribers() > 0)
        {
          const Eigen::Affine3f box_to_cloud = crop_transform.inverse();
          const float min_x = static_cast<float>(cropbox_min_x_);
          const float max_x = static_cast<float>(cropbox_max_x_);
          const float min_y = static_cast<float>(cropbox_min_y_);
          const float max_y = static_cast<float>(cropbox_max_y_);
          const float min_z = static_cast<float>(cropbox_min_z_);
          const float max_z = static_cast<float>(cropbox_max_z_);
          const Eigen::Vector3f corners[8] = {
            {min_x, min_y, min_z}, {max_x, min_y, min_z}, {max_x, max_y, min_z}, {min_x, max_y, min_z},
            {min_x, min_y, max_z}, {max_x, min_y, max_z}, {max_x, max_y, max_z}, {min_x, max_y, max_z},
          };
          static const int edges[12][2] = {
            {0, 1}, {1, 2}, {2, 3}, {3, 0},
            {4, 5}, {5, 6}, {6, 7}, {7, 4},
            {0, 4}, {1, 5}, {2, 6}, {3, 7},
          };

          visualization_msgs::Marker marker;
          marker.header.stamp = stamp;
          marker.header.frame_id = cloud_frame_;
          marker.ns = "cropbox";
          marker.id = 0;
          marker.type = visualization_msgs::Marker::LINE_LIST;
          marker.action = visualization_msgs::Marker::ADD;
          marker.pose.orientation.w = 1.0;
          marker.scale.x = 0.03;
          marker.color.r = 1.0f;
          marker.color.g = 0.4f;
          marker.color.b = 0.0f;
          marker.color.a = 1.0f;
          marker.lifetime = ros::Duration(0.0);
          marker.points.reserve(24);
          for (const auto& edge : edges)
          {
            const Eigen::Vector3f p0 = box_to_cloud * corners[edge[0]];
            const Eigen::Vector3f p1 = box_to_cloud * corners[edge[1]];
            marker.points.emplace_back();
            marker.points.back().x = p0.x();
            marker.points.back().y = p0.y();
            marker.points.back().z = p0.z();
            marker.points.emplace_back();
            marker.points.back().x = p1.x();
            marker.points.back().y = p1.y();
            marker.points.back().z = p1.z();
          }
          cropbox_marker_pub_.publish(marker);
        }

        if (cropbox_enable_)
        {
          pcl::PointCloud<pcl::PointXYZI>::Ptr cropped(new pcl::PointCloud<pcl::PointXYZI>());
          pcl::CropBox<pcl::PointXYZI> crop;
          crop.setInputCloud(body_cloud);
          crop.setMin(Eigen::Vector4f(static_cast<float>(cropbox_min_x_), static_cast<float>(cropbox_min_y_),
                                      static_cast<float>(cropbox_min_z_), 1.0f));
          crop.setMax(Eigen::Vector4f(static_cast<float>(cropbox_max_x_), static_cast<float>(cropbox_max_y_),
                                      static_cast<float>(cropbox_max_z_), 1.0f));
          crop.setTransform(crop_transform);
          crop.setNegative(cropbox_negative_);
          crop.filter(*cropped);
          if (cropped->empty())
          {
            return std::nullopt;
          }
          body_cloud = cropped;
        }
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (latest_frame_ && stamp < latest_frame_->timestamp)
    {
      return std::nullopt;
    }

    FrontendFrame frame;
    frame.timestamp = stamp;
    frame.cloud_ptr = body_cloud;
    frame.odometry.header.stamp = stamp;
    frame.odometry.pose.pose = matrixToPose(*pose);
    frame.camera_init2body = frame.odometry.pose.pose;

    latest_frame_ = frame;
    frontend_frames_.push_back(frame);
    while (frontend_frames_.size() > history_frame_num_) {
      frontend_frames_.pop_front();
    }
    return frame;
  }

  std::optional<std::vector<FrontendFrame>> FrontendFramesManager::captureLatest()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (frontend_frames_.empty())
    {
      return std::nullopt;
    }
    const std::size_t count = std::min(tracking_frame_, frontend_frames_.size());

    return std::vector<FrontendFrame>(frontend_frames_.end() - static_cast<std::ptrdiff_t>(count),
                                      frontend_frames_.end());
  }

  std::optional<Eigen::Matrix4d> FrontendFramesManager::poseToMatrix(const geometry_msgs::Pose& pose)
  {
    Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    if (!rotation.coeffs().allFinite() || rotation.norm() <= 1.0e-12)
    {
      return std::nullopt;
    }
    rotation.normalize();

    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    matrix.block<3, 3>(0, 0) = rotation.toRotationMatrix();
    matrix.block<3, 1>(0, 3) = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
    return matrix.allFinite() ? std::optional<Eigen::Matrix4d>(matrix) : std::nullopt;
  }

  std::optional<Eigen::Matrix4d> FrontendFramesManager::poseAt(const double timestamp,
                                                               const double tolerance_seconds) const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (odom_frames_.empty() || !std::isfinite(timestamp) || !std::isfinite(tolerance_seconds) ||
        tolerance_seconds < 0.0)
    {
      return std::nullopt;
    }

    const auto right = std::lower_bound(
      odom_frames_.begin(), odom_frames_.end(), timestamp,
      [](const OdomSample& sample, const double query) { return sample.timestamp.toSec() < query; });

    const auto accept_nearest = [&](const OdomSample& sample) -> std::optional<Eigen::Matrix4d> {
      if (!std::isfinite(sample.timestamp.toSec()) ||
          std::abs(sample.timestamp.toSec() - timestamp) > tolerance_seconds)
      {
        return std::nullopt;
      }
      return sample.pose;
    };

    if (right == odom_frames_.begin())
    {
      return accept_nearest(*right);
    }
    if (right == odom_frames_.end())
    {
      return accept_nearest(*std::prev(right));
    }

    const OdomSample& left_sample = *std::prev(right);
    const OdomSample& right_sample = *right;
    const double left_gap = timestamp - left_sample.timestamp.toSec();
    const double right_gap = right_sample.timestamp.toSec() - timestamp;
    const double span = right_sample.timestamp.toSec() - left_sample.timestamp.toSec();
    if (!std::isfinite(span) || span <= 1.0e-12 ||
        left_gap > tolerance_seconds || right_gap > tolerance_seconds)
    {
      return left_gap <= right_gap ? accept_nearest(left_sample) : accept_nearest(right_sample);
    }

    const double alpha = std::clamp(left_gap / span, 0.0, 1.0);
    Eigen::Quaterniond left_rotation(left_sample.pose.block<3, 3>(0, 0));
    Eigen::Quaterniond right_rotation(right_sample.pose.block<3, 3>(0, 0));
    if (left_rotation.dot(right_rotation) < 0.0)
    {
      right_rotation.coeffs() *= -1.0;
    }

    Eigen::Matrix4d interpolated = Eigen::Matrix4d::Identity();
    interpolated.block<3, 3>(0, 0) = left_rotation.slerp(alpha, right_rotation).toRotationMatrix();
    interpolated.block<3, 1>(0, 3) =
      (1.0 - alpha) * left_sample.pose.block<3, 1>(0, 3) + alpha * right_sample.pose.block<3, 1>(0, 3);
    return interpolated.allFinite() ? std::optional<Eigen::Matrix4d>(interpolated) : std::nullopt;
  }

  std::optional<OdomSample> FrontendFramesManager::latestOdometry() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (odom_frames_.empty())
    {
      return std::nullopt;
    }
    return odom_frames_.back();
  }
}
