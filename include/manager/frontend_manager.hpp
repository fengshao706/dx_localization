//
// Created by root on 2026/12/20.
//

#ifndef DX_LOCALIZATION_FRONTEND_MANAGER_HPP
#define DX_LOCALIZATION_FRONTEND_MANAGER_HPP

#include <ros/ros.h>
#include <geometry_msgs/Pose.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Geometry>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "common/config_server.hpp"
#include "common/types.hpp"

namespace tf2_ros
{
  class Buffer;
}

namespace dx_localization
{
  class FrontendFramesManager
  {
  public:
    FrontendFramesManager(ros::NodeHandle& local_nh, ConfigServer& config_server,
                          const tf2_ros::Buffer& tf_buffer);

    /**@brief 格式化前端里程计消息，将nav_msgs::Odometry消息类型转化为OdomSample并存入deque容器中
     *@param odometry 前端里程计消息
     * **/
    bool submitOdometry(const nav_msgs::Odometry& odometry);

    /**@brief 格式化前端帧消息，将整个前端帧封装为FrontendFrame类型并加入到deque容器中
     *@param stamp 点云帧时间戳
     *@param cloud 点云
     *@param tolerance_seconds 从前端里程计deque容器中查找最近帧的最大容忍时间
     *@return 当前前端帧
     * **/
    std::optional<FrontendFrame> submitCloud(const ros::Time& stamp,
                                             const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                             const double tolerance_seconds);

    /**@brief 从缓存的前端帧里捕获最近的一系列前端帧返回，帧数由tracking_frame定义
     * **/
    std::optional<std::vector<FrontendFrame>> captureLatest();

    /**@brief 从odom_frame中按照给定时间戳查找时间戳在容差之内的历史位姿
     *@param timestamp 历史时间戳
     *@param tolerance_seconds 时间戳容差
     *@return 历史位姿
     * **/
    std::optional<Eigen::Matrix4d> poseAt(const double timestamp, const double tolerance_seconds) const;

    /**@brief 获取最新一帧里程计位姿
     * **/
    std::optional<OdomSample> latestOdometry() const;

  private:
    static geometry_msgs::Pose matrixToPose(const Eigen::Matrix4d& matrix);
    static std::optional<Eigen::Matrix4d> poseToMatrix(const geometry_msgs::Pose& pose);

    ros::NodeHandle& local_nh_;
    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    ros::Publisher cropbox_marker_pub_;
    bool cropbox_enable_ = false;
    bool cropbox_negative_ = true;
    std::string cropbox_frame_;
    std::string cloud_frame_ = "body";
    double cropbox_min_x_ = -0.6;
    double cropbox_max_x_ = 0.6;
    double cropbox_min_y_ = -0.6;
    double cropbox_max_y_ = 0.6;
    double cropbox_min_z_ = -0.3;
    double cropbox_max_z_ = 1.8;
    double cropbox_tf_timeout_ = 0.1;
    std::size_t history_frame_num_;
    std::size_t odom_history_num_;
    std::size_t tracking_frame_;
    std::optional<FrontendFrame> latest_frame_; //最新一帧通过校验的帧
    std::deque<FrontendFrame> frontend_frames_; //通过校验并添加的帧集合
    std::deque<OdomSample> odom_frames_; //里程计时间线，供 poseAt 反查/插值
    mutable std::mutex mutex_;
  };
}

#endif //DX_LOCALIZATION_FRONTEND_MANAGER_HPP
