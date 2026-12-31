//
// Created by root on 2026/12/5.
//

#ifndef DX_LOCALIZATION_TOOLS_H
#define DX_LOCALIZATION_TOOLS_H

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <geometry_msgs/Pose.h>
#include <pcl/common/transforms.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <ros/ros.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include "common/config_server.hpp"
#include "common/logging.hpp"

static bool isFinitePose(const geometry_msgs::Pose& pose)
{
  return std::isfinite(pose.position.x) && std::isfinite(pose.position.y) && std::isfinite(pose.position.z) &&
         std::isfinite(pose.orientation.x) && std::isfinite(pose.orientation.y) &&
         std::isfinite(pose.orientation.z) && std::isfinite(pose.orientation.w);
}

static bool samePose(const geometry_msgs::Pose& lhs, const geometry_msgs::Pose& rhs)
{
  return lhs.position.x == rhs.position.x && lhs.position.y == rhs.position.y && lhs.position.z == rhs.position.z &&
         lhs.orientation.x == rhs.orientation.x && lhs.orientation.y == rhs.orientation.y &&
         lhs.orientation.z == rhs.orientation.z && lhs.orientation.w == rhs.orientation.w;
}

namespace dx_localization
{
  [[nodiscard]] inline std::optional<Eigen::Matrix4d> poseToMatrix(const geometry_msgs::Pose& pose)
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

  template <typename T_Snapshot>
  class SnapshotManager
  {
  public:
    template <typename Func>
    auto read(Func&& func) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return std::forward<Func>(func)(snapshot_);
    }

    template <typename Func>
    auto write(Func&& func)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return std::forward<Func>(func)(snapshot_);
    }

  private:
    mutable std::mutex mutex_;
    T_Snapshot snapshot_;
  };

  template <typename T>
  class BoundedQueue
  {
  public:
    /**@brief 有界线程安全队列
   * **/
    explicit BoundedQueue(const std::size_t capacity) : capacity_(std::max<std::size_t>(1, capacity)) {}

    bool push(T value)
    {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_)
        {
          return false;
        }
        if (queue_.size() >= capacity_)
        {
          queue_.pop_front();
        }
        queue_.push_back(std::move(value));
      }
      condition_.notify_one();
      return true;
    }

    bool pop(T& value)
    {
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [this]() { return stopped_ || !queue_.empty(); });
      if (queue_.empty())
      {
        return false;
      }
      value = std::move(queue_.front());
      queue_.pop_front();
      return true;
    }

    void clear()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.clear();
    }

    void stop()
    {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
      }
      condition_.notify_all();
    }

  private:
    std::size_t capacity_;
    std::deque<T> queue_;
    std::mutex mutex_;
    std::condition_variable condition_; //条件变量，用于线程之间的等待和通知
    bool stopped_ = false; //停止标志
  };

  /**@brief 从world2body系中去除yaw旋转，构建level2body系
   * **/
  inline Eigen::Matrix4d level2BodyTransform(const Eigen::Matrix4d& world2body,
                                             const bool preserve_yaw = true)
  {
    const Eigen::Matrix3d R_wb = world2body.block<3, 3>(0, 0);
    Eigen::Matrix4d T_level_body = Eigen::Matrix4d::Identity();
    if (preserve_yaw)
    {
      T_level_body.block<3, 3>(0, 0) = R_wb;
      return T_level_body;
    }

    const double yaw = std::atan2(R_wb(1, 0), R_wb(0, 0));
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    Eigen::Matrix3d R_yaw;
    R_yaw << c, -s, 0.0,
             s, c, 0.0,
             0.0, 0.0, 1.0;

    T_level_body.block<3, 3>(0, 0) = R_yaw.transpose() * R_wb;
    return T_level_body;
  }

  /**@brief 将在body系下的相对于world系下歪斜的点云掰到和world系对齐并保留yaw旋转以及平移变换
   *@param cloud body系点云
   *@param config_server config_server
   *@param tf_buffer tf_buffer
   * **/
  [[nodiscard]] inline pcl::PointCloud<pcl::PointXYZI>::Ptr alignRollPitchToWorld(
    const pcl::PointCloud<pcl::PointXYZI>& cloud,
    const ConfigServer& config_server,
    const tf2_ros::Buffer& tf_buffer,
    const ros::Time& stamp = ros::Time(0),
    const bool preserve_yaw = true,
    Eigen::Matrix4d* level2body_out = nullptr)
  {
    if (level2body_out)
    {
      *level2body_out = Eigen::Matrix4d::Identity();
    }
    if (cloud.empty())
    {
      return pcl::PointCloud<pcl::PointXYZI>::Ptr();
    }
    const std::string world_frame = config_server.get<std::string>("ros/odom_frame", "camera_init");
    const std::string cloud_frame = config_server.get<std::string>("ros/cloud_frame", "body");
    if (world_frame.empty() || cloud_frame.empty() || world_frame == cloud_frame)
    {
      return pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>(cloud));
    }

    geometry_msgs::TransformStamped transform;
    const double timeout = config_server.get<double>("scan_context/tf_timeout", 0.1);
    try
    {
      transform = tf_buffer.lookupTransform(world_frame, cloud_frame, stamp, ros::Duration(timeout));
    }
    catch (const tf2::TransformException& ex)
    {
      DX_LOG_WARN("relocalization", "scan context level TF failed {} -> {}: {}",
                  world_frame, cloud_frame, ex.what());
      return pcl::PointCloud<pcl::PointXYZI>::Ptr();
    }

    Eigen::Quaterniond rotation(transform.transform.rotation.w, transform.transform.rotation.x,
                                transform.transform.rotation.y, transform.transform.rotation.z); //世界系到body系的旋转部分
    if (!rotation.coeffs().allFinite() || rotation.norm() <= 1.0e-12)
    {
      DX_LOG_ERROR("relocalization", "scan context level invalid rotation {} -> {}", world_frame, cloud_frame);
      return pcl::PointCloud<pcl::PointXYZI>::Ptr();
    }
    rotation.normalize();

    Eigen::Matrix4d world_from_body = Eigen::Matrix4d::Identity();
    world_from_body.block<3, 3>(0, 0) = rotation.toRotationMatrix();
    const Eigen::Matrix4d level2body_d = level2BodyTransform(world_from_body, preserve_yaw);
    if (level2body_out)
    {
      *level2body_out = level2body_d;
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr output(new pcl::PointCloud<pcl::PointXYZI>()); //level系下的点云
    pcl::transformPointCloud(cloud, *output, level2body_d.cast<float>());
    if (output->empty())
    {
      return pcl::PointCloud<pcl::PointXYZI>::Ptr();
    }
    return output;
  }
}

#endif //DX_LOCALIZATION_TOOLS_H
