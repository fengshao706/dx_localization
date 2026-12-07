//
// Created by root on 2026/11/29.
//

#ifndef DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#define DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iterator>
#include <mutex>
#include <memory>
#include <optional>
#include <vector>
#include <Eigen/Geometry>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/PointCloud2.h>

namespace dx_localization
{
  class FrontendFramesManager
  {
  public:
    FrontendFramesManager(ros::NodeHandle& local_nh, ConfigServer& config_server) : local_nh_(local_nh), config_server_(config_server)
    {

    }

  private:
    bool isAllowAcceptance(const FrontendFrame& frame, std::uint64_t epoch) const
    {
      if (frame.epoch != epoch || !std::isfinite(frame.timestamp.toSec()) ||
        !frame.cloud_ptr || frame.cloud_ptr->empty() ||
        (restart_after_ && frame.timestamp <= *restart_after_))
      {
        //不合法时直接返回false
        return false;
      }
      // Reset 完成会清空最新帧并递增 epoch，因此时间重启只允许跨越显式事务。
      return !latest_frame_.has_value() || frame.epoch != latest_frame_->epoch ||
        frame.timestamp >= latest_frame_->timestamp;
    }

    void appendLocked(const FrontendFrame& frame)
    {
      latest_frame_ = frame;

      if (!frontend_frames_.empty() && (frame.epoch != frontend_frames_.back().epoch ||
                                      frame.timestamp.toSec() + 1.0e-3 < frontend_frames_.back().timestamp.toSec())) { //epoch更新或者消息时间戳错乱的情况
        frontend_frames_.clear();
                                      }
      frontend_frames_.push_back(frame);
      const int max_frames = config_server_.get<int>("frontend/history_frame_num",10);
      while (frontend_frames_.size() > std::max<std::size_t>(1, max_frames)) {
        frontend_frames_.pop_front();
      }
    }

    bool tryAppendLocked(const FrontendFrame& frame, std::uint64_t epoch)
    {
      if (epoch != epoch_ || !isAllowAcceptance(frame, epoch_))
      {
        return false;
      }
      appendLocked(frame);
      return true;
    }

    bool submitOdometryLocked(const nav_msgs::Odometry& odometry)
    {
      const ros::Time stamp = odometry.header.stamp;
      if (!std::isfinite(stamp.toSec()) || (restart_after_ && stamp <= *restart_after_))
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
      odom_frames_.push_back(OdomSample{stamp, *matrix});
      const std::size_t max_frames = static_cast<std::size_t>(std::max(1, config_server_.get<int>("frontend/odom_history_num", 200)));
      while (odom_frames_.size() > max_frames)
      {
        odom_frames_.pop_front();
      }
      return true;
    }

    std::optional<FrontendFrame> submitCloudLocked(const ros::Time& stamp,
                                                   const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                                   const double tolerance_seconds)
    {
      if (!cloud || cloud->empty() || !std::isfinite(stamp.toSec()))
      {
        return std::nullopt;
      }
      const auto pose = poseAtLocked(stamp.toSec(), tolerance_seconds);
      if (!pose)
      {
        return std::nullopt;
      }

      FrontendFrame frame;
      frame.timestamp = stamp;
      frame.epoch = epoch_;
      frame.cloud_ptr = cloud;
      frame.odometry.header.stamp = stamp;
      frame.odometry.pose.pose = matrixToPose(*pose);
      frame.camera_init2body = frame.odometry.pose.pose;

      if (!tryAppendLocked(frame, epoch_))
      {
        return std::nullopt;
      }
      return frame;
    }

    static geometry_msgs::Pose matrixToPose(const Eigen::Matrix4d& matrix)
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

  public:
    bool submitOdometry(const nav_msgs::Odometry& odometry)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return submitOdometryLocked(odometry);
    }

    std::optional<FrontendFrame> submitCloud(const ros::Time& stamp,
                                             const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                             const double tolerance_seconds)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return submitCloudLocked(stamp, cloud, tolerance_seconds);
    }

    bool tryAppend(const FrontendFrame& frame, std::uint64_t epoch)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return tryAppendLocked(frame, epoch);
    }

    void reset(const ros::Time& restart_after)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      frontend_frames_.clear();
      odom_frames_.clear();
      latest_frame_.reset();
      restart_after_ = restart_after;
      ++epoch_;
    }

    std::uint64_t currentEpoch() const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return epoch_;
    }

    TrackingSourceSnapshot capture(const int runtime_key_frame_index, const FrontendFrame& reference) {
      std::lock_guard<std::mutex> lock(mutex_);
      const std::size_t frame_limit = static_cast<std::size_t>(std::max(1, config_server_.get<int>("frontend/tracking_frame",5)));

      std::vector<FrontendFrame> tracking_frames;

      const std::size_t count = std::min(frame_limit, frontend_frames_.size());
      tracking_frames.assign(frontend_frames_.end() - static_cast<std::ptrdiff_t>(count),
                             frontend_frames_.end());

      TrackingSourceSnapshot snapshot;
      snapshot.runtime_key_frame_index = runtime_key_frame_index;
      snapshot.reference = reference;
      snapshot.source_frames = std::move(tracking_frames);
      return snapshot;
    }

  private:
    static std::optional<Eigen::Matrix4d> poseToMatrix(const geometry_msgs::Pose& pose)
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

  public:
    std::optional<Eigen::Matrix4d> poseAt(const double timestamp, const double tolerance_seconds) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return poseAtLocked(timestamp, tolerance_seconds);
    }

  private:
    std::optional<Eigen::Matrix4d> poseAtLocked(const double timestamp, const double tolerance_seconds) const
    {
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

  private:
    ros::NodeHandle& local_nh_;
    ConfigServer& config_server_;
    std::optional<ros::Time> restart_after_;
    std::optional<FrontendFrame> latest_frame_; //最新一帧通过校验的帧
    std::deque<FrontendFrame> frontend_frames_; //通过校验并添加的帧集合
    std::deque<OdomSample> odom_frames_; //里程计时间线，供 poseAt 反查/插值
    mutable std::mutex mutex_;
    std::uint64_t epoch_ = 0;
  };

  class LocalizationManager
  {
  public:
    LocalizationManager(ros::NodeHandle& nh, ConfigServer& config_server)
      : frames_(nh, config_server)
    {
      const std::string odometry_topic = config_server.get<std::string>("ros/odometry_topic", "/fastlio/odometry");
      const std::string cloud_topic = config_server.get<std::string>("ros/cloud_registered_body_topic", "/cloud_registered_body");
      const int queue_size = config_server.get<int>("common/queue_size", 10);
      sync_tolerance_ = config_server.get<double>("frontend/sync_tolerance", 0.05);

      odometry_sub_ = nh.subscribe(odometry_topic, queue_size, &LocalizationManager::onOdometry, this);
      cloud_sub_ = nh.subscribe(cloud_topic, queue_size, &LocalizationManager::onCloudBody, this);
    }

    FrontendFramesManager frames_;

  private:
    void onOdometry(const nav_msgs::OdometryConstPtr& msg)
    {
      frames_.submitOdometry(*msg);
    }

    void onCloudBody(const sensor_msgs::PointCloud2ConstPtr& msg)
    {
      pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
      pcl::fromROSMsg(*msg, *cloud);
      frames_.submitCloud(msg->header.stamp, cloud, sync_tolerance_);
    }

    ros::Subscriber odometry_sub_;
    ros::Subscriber cloud_sub_;
    double sync_tolerance_ = 0.05;
  };
}

#endif //DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
