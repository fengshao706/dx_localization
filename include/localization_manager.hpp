//
// Created by root on 2026/11/29.
//

#ifndef DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#define DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>
#include <Eigen/Geometry>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf2_ros/buffer.h>
#include "common/config_server.hpp"
#include "common/state_machine.hpp"
#include "common/types.hpp"
#include "key_frame_map.hpp"
#include "graph/regis_factor.hpp"
#include "graph/graph_manager.hpp"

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

    /**@brief 从缓存的前端帧里捕获最新的一系列帧打包成快照返回
     * **/
    std::optional<TrackingSourceSnapshot> captureLatest(const int runtime_key_frame_index)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (frontend_frames_.empty())
      {
        return std::nullopt;
      }
      const std::size_t frame_limit = static_cast<std::size_t>(std::max(1, config_server_.get<int>("frontend/tracking_frame", 5)));
      const std::size_t count = std::min(frame_limit, frontend_frames_.size());

      TrackingSourceSnapshot snapshot;
      snapshot.runtime_key_frame_index = runtime_key_frame_index;
      snapshot.reference = frontend_frames_.back();
      snapshot.source_frames.assign(frontend_frames_.end() - static_cast<std::ptrdiff_t>(count),
                                    frontend_frames_.end());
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

  class LocalizationManager
  {
  public:
    LocalizationManager(ros::NodeHandle& nh, ConfigServer& config_server,
                        std::vector<PriorMapFrame>& prior_map_frames,
                        const tf2_ros::Buffer& tf_buffer)
      : frames_(nh, config_server),
        key_frame_map_(config_server),
        regis_factor_(prior_map_frames, config_server),
        config_server_(config_server),
        tf_buffer_(tf_buffer),
        frontend_queue_(static_cast<std::size_t>(std::max(1, config_server.get<int>("localization/frontend_queue_capacity", 2)))),
        registration_queue_(static_cast<std::size_t>(std::max(1, config_server.get<int>("localization/registration_queue_capacity", 8)))),
        relocalization_queue_(1)
    {
      const std::string odometry_topic = config_server.get<std::string>("ros/odometry_topic", "/fastlio/odometry");
      const std::string cloud_topic = config_server.get<std::string>("ros/cloud_registered_body_topic", "/cloud_registered_body");
      const int queue_size = config_server.get<int>("common/queue_size", 10);
      sync_tolerance_ = config_server.get<double>("frontend/sync_tolerance", 0.05);

      regis_factor_.initialize();
      graph_manager_.setChangeCallback([this]() { markOptimizationDirty(); });

      odometry_sub_ = nh.subscribe(odometry_topic, queue_size, &LocalizationManager::onOdometry, this);
      cloud_sub_ = nh.subscribe(cloud_topic, queue_size, &LocalizationManager::onCloudBody, this);

      startWorkers();
    }

    ~LocalizationManager()
    {
      odometry_sub_.shutdown();
      cloud_sub_.shutdown();
      stopWorkers();
    }

    /**@brief 检查定位状态机状态以及重定位序列，在需要时投递重定位请求
     * **/
    bool relocalizeIfNeeded(const LocalizationSnapshot& snapshot, const std::vector<int>& candidate_indices)
    {
      switch (snapshot.current_state)
      {
        case LocalizationStatus::Initializing:
        case LocalizationStatus::Suspect:
        case LocalizationStatus::Lost:
          if (relocalization_requested_.exchange(true)) //已经有重定位请求
          {
            return false;
          }
          if (!relocalization_queue_.push(candidate_indices))
          {
            relocalization_requested_ = false;
            return false;
          }
          return true;
        default:
          return false;
      }
    }

    FrontendFramesManager frames_;
    KeyFrameMap key_frame_map_;
    RegisFactor regis_factor_;
    GraphManager graph_manager_;

  private:
    /**@brief 将收到的里程计消息给到前端模块
     * **/
    void onOdometry(const nav_msgs::OdometryConstPtr& msg)
    {
      frames_.submitOdometry(*msg);
    }

    /**@brief 将前端去畸变点云给到前端队列模块
     * **/
    void onCloudBody(const sensor_msgs::PointCloud2ConstPtr& msg)
    {
      pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
      pcl::fromROSMsg(*msg, *cloud);
      auto frame = frames_.submitCloud(msg->header.stamp, cloud, sync_tolerance_);
      if (frame)
      {
        frontend_queue_.push(std::move(*frame));
      }
    }

    /**@brief 从配置文件指定的参数中读取并构造协方差
     * **/
    Eigen::Matrix<double, 6, 6> odometryCovariance() const
    {
      const double trans_std = config_server_.get<double>("frontend/odom_trans_std", 0.05);
      const double rot_std = config_server_.get<double>("frontend/odom_rot_std", 0.02);
      const double trans_var = trans_std * trans_std;
      const double rot_var = rot_std * rot_std;

      Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Zero();
      covariance(0, 0) = covariance(1, 1) = covariance(2, 2) = trans_var;
      covariance(3, 3) = covariance(4, 4) = covariance(5, 5) = rot_var;
      return covariance;
    }

    /**@brief 添加新因子时，标记原优化数据为脏数据，即告知优化线程允许优化
     * **/
    void markOptimizationDirty()
    {
      {
        std::lock_guard<std::mutex> lock(optimization_mutex_);
        optimization_dirty_ = true;
      }
      optimization_condition_.notify_one();
    }

    /**@brief 开启所有线程
     * **/
    void startWorkers()
    {
      try
      {
        frontend_thread_ = std::thread(&LocalizationManager::frontendLoop, this);
        registration_thread_ = std::thread(&LocalizationManager::registrationLoop, this);
        relocalization_thread_ = std::thread(&LocalizationManager::relocalizationLoop, this);
        optimization_thread_ = std::thread(&LocalizationManager::optimizationLoop, this);
      }
      catch (...)
      {
        stopWorkers();
        throw;
      }
    }

    /**@brief 关闭所有线程
     * **/
    void stopWorkers()
    {
      if (stopping_.exchange(true))
      {
        return;
      }
      frontend_queue_.stop();
      registration_queue_.stop();
      relocalization_queue_.stop();
      optimization_condition_.notify_all();

      if (frontend_thread_.joinable()) frontend_thread_.join();
      if (registration_thread_.joinable()) registration_thread_.join();
      if (relocalization_thread_.joinable()) relocalization_thread_.join();
      if (optimization_thread_.joinable()) optimization_thread_.join();
    }

    /**@brief 前端线程更新循环
     * **/
    void frontendLoop()
    {
      FrontendFrame frame; //最早入队的帧
      while (!stopping_ && frontend_queue_.pop(frame))
      {
        const std::uint64_t generation = generation_.load();
        if (frame.epoch != frames_.currentEpoch() || !key_frame_map_.shouldCreateKeyframe(frame)) //从缓冲区里面获取最旧的帧，判断其代次与当前队列的代次是否相同，以及是否需要建关键帧，不需要就跳过
        {
          continue;
        }

        std::lock_guard<std::mutex> lock(backend_mutex_);
        if (generation_.load() != generation || frame.epoch != frames_.currentEpoch())
        {
          continue;
        }

        Keyframe previous; //之前的最新关键帧
        const bool has_previous = key_frame_map_.getLatest(&previous);
        const int key = key_frame_map_.insert(frame);
        if (key < 0)
        {
          continue;
        }

        Keyframe current; //当前的最新关键帧
        if (has_previous && key_frame_map_.get(key, &current))
        {
          const Eigen::Matrix4d relative = previous.odom_pose.inverse() * current.odom_pose;
          graph_manager_.addOdometryFactor(previous.index, key, relative, odometryCovariance(), current.timestamp); //正式添加里程计因子
        }

        const int max_keyframes = config_server_.get<int>("localization/max_keyframes", 0);
        if (max_keyframes > 0)
        {
          key_frame_map_.retainLatest(static_cast<std::size_t>(max_keyframes));
        }

        registration_queue_.push(key);
      }
    }

    /**@brief 配准线程更新循环
     * **/
    void registrationLoop()
    {
      int key = -1; //最早入队的key
      while (!stopping_ && registration_queue_.pop(key))
      {
        const std::uint64_t generation = generation_.load();

        Keyframe current; //要配准的当前帧
        if (!key_frame_map_.get(key, &current) || !current.cloud)
        {
          continue;
        }
        const auto source_cloud = current.cloud.load();
        if (!source_cloud || source_cloud->empty())
        {
          continue;
        }

        const int submap_count = std::max(1, config_server_.get<int>("localization/submap_count", 5));
        const double submap_radius = config_server_.get<double>("localization/submap_radius", 10.0);
        const Eigen::Vector3d position = current.optimized_pose.block<3, 1>(0, 3);
        const std::vector<int> neighbors = key_frame_map_.nearestKeyframeIndices(
          position, static_cast<std::size_t>(submap_count + 1), submap_radius);

        int center_key = -1; //距离自身最近的目标子图的key
        for (const int neighbor : neighbors)
        {
          if (neighbor != key)
          {
            center_key = neighbor;
            break;
          }
        }
        if (center_key < 0)
        {
          continue;
        }

        Keyframe center; //最近的子图key所对应关键帧
        if (!key_frame_map_.get(center_key, &center)) //获取最近的子图key所对应关键帧
        {
          continue;
        }

        const auto target_cloud = key_frame_map_.buildSpatialSubmap(
          center_key, static_cast<std::size_t>(submap_count), submap_radius, key); //大点云
        if (!target_cloud || target_cloud->empty())
        {
          continue;
        }

        const Eigen::Matrix4d initial_guess = center.optimized_pose.inverse() * current.optimized_pose;
        Eigen::Matrix4d relative_pose;
        Eigen::Matrix<double, 6, 6> covariance;
        if (!regis_factor_.regisLocal(source_cloud, target_cloud, initial_guess, relative_pose, covariance))
        {
          continue;
        }

        std::lock_guard<std::mutex> lock(backend_mutex_);
        if (generation_.load() != generation)
        {
          continue;
        }
        graph_manager_.addRegistrationFactor(center_key, key, relative_pose, covariance, current.timestamp);
      }
    }

    /**@brief 重定位线程更新循环
     * **/
    void relocalizationLoop()
    {
      std::vector<int> candidates;
      while (!stopping_ && relocalization_queue_.pop(candidates))
      {
        const std::uint64_t generation = generation_.load();
        const auto snapshot = frames_.captureLatest(0);
        if (!snapshot || snapshot->source_frames.empty())
        {
          relocalization_requested_ = false;
          continue;
        }

        Eigen::Matrix4d anchor_pose;
        Eigen::Matrix<double, 6, 6> anchor_covariance;
        int matched_prior_index = -1;
        if (!regis_factor_.regisPrior(snapshot->source_frames, candidates, tf_buffer_,
                                      anchor_pose, anchor_covariance, matched_prior_index))
        {
          relocalization_requested_ = false;
          continue;
        }

        std::lock_guard<std::mutex> lock(backend_mutex_);
        if (generation_.load() != generation || frames_.currentEpoch() != snapshot->reference.epoch)
        {
          relocalization_requested_ = false;
          continue;
        }

        ++generation_;
        graph_manager_.reset();
        key_frame_map_.clear();
        frames_.reset(snapshot->reference.timestamp);
        frontend_queue_.clear();
        registration_queue_.clear();

        FrontendFrame anchor_frame = snapshot->reference;
        anchor_frame.epoch = frames_.currentEpoch();
        const int anchor_key = key_frame_map_.insert(anchor_frame, anchor_pose);
        if (anchor_key >= 0)
        {
          graph_manager_.addPriorFactor(anchor_key, anchor_pose, anchor_covariance, anchor_frame.timestamp.toSec());
        }

        relocalization_requested_ = false;
      }
    }

    void optimizationLoop()
    {
      while (true)
      {
        std::unique_lock<std::mutex> lock(optimization_mutex_);
        optimization_condition_.wait(lock, [this]() { return stopping_ || optimization_dirty_; });
        if (stopping_)
        {
          break;
        }
        optimization_dirty_ = false;
        lock.unlock();

        const std::uint64_t generation = generation_.load();
        if (!graph_manager_.optimize())
        {
          continue;
        }

        const std::vector<int> keys = key_frame_map_.indices();
        const auto poses = graph_manager_.getOptimizedPoses(keys);
        if (poses.empty())
        {
          continue;
        }

        std::lock_guard<std::mutex> session(backend_mutex_);
        if (generation_.load() != generation)
        {
          continue;
        }
        key_frame_map_.updateOptimizedPoses(poses);
      }
    }

    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    ros::Subscriber odometry_sub_;
    ros::Subscriber cloud_sub_;
    double sync_tolerance_ = 0.05;

    std::atomic<bool> stopping_{false};
    std::atomic<bool> relocalization_requested_{false};
    std::atomic<std::uint64_t> generation_{0};
    std::mutex backend_mutex_;

    BoundedQueue<FrontendFrame> frontend_queue_;
    BoundedQueue<int> registration_queue_;
    BoundedQueue<std::vector<int>> relocalization_queue_;

    std::mutex optimization_mutex_;
    std::condition_variable optimization_condition_;
    bool optimization_dirty_ = false;

    std::thread frontend_thread_;
    std::thread registration_thread_;
    std::thread relocalization_thread_;
    std::thread optimization_thread_;
  };
}

#endif //DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
