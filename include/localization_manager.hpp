//
// Created by root on 2026/11/29.
//

#ifndef DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#define DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/PoseStamped.h>
#include <pcl/point_cloud.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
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
#include <std_srvs/Trigger.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include "common/config_server.hpp"
#include "common/state_machine.hpp"
#include "common/types.hpp"
#include "key_frame_map.hpp"
#include "graph/regis_factor.hpp"
#include "graph/graph_manager.hpp"

namespace dx_localization
{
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
      odom_frames_.push_back(OdomSample{stamp, *matrix, odometry.header.frame_id});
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

    /**@brief 锁内重置缓存前端帧，里程计帧，最新前端帧，并增加代次以及给restart_after_赋值
     * **/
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

    /**@brief 从缓存的前端帧里捕获最近的一系列前端帧返回
     * **/
    std::optional<std::vector<FrontendFrame>> captureLatest()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (frontend_frames_.empty())
      {
        return std::nullopt;
      }
      const std::size_t frame_limit = static_cast<std::size_t>(std::max(1, config_server_.get<int>("frontend/tracking_frame", 5)));
      const std::size_t count = std::min(frame_limit, frontend_frames_.size());

      return std::vector<FrontendFrame>(frontend_frames_.end() - static_cast<std::ptrdiff_t>(count),
                                        frontend_frames_.end());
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

    /**@brief 获取最新一条里程计样本
     * **/
    std::optional<OdomSample> latestOdometry() const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (odom_frames_.empty())
      {
        return std::nullopt;
      }
      return odom_frames_.back();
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

  enum class RecoveryMode
  {
    Light,
    Full,
  };

  struct RecoveryRequest
  {
    RecoveryMode mode = RecoveryMode::Full;
    bool reset_frontend = false;
  };

  class LocalizationManager
  {
    struct RegistrationRequest
    {
      int key = -1;
      std::uint64_t generation = 0;
    };

    enum class RegistrationOutcomeType
    {
      Failed,
      Consistent,
      Conflict,
    };

    struct RegistrationOutcome
    {
      std::uint64_t generation = 0;
      RegistrationOutcomeType type = RegistrationOutcomeType::Failed;
    };

  public:
    LocalizationManager(ros::NodeHandle& nh, ConfigServer& config_server,
                        std::vector<PriorMapFrame>& prior_map_frames,
                        const tf2_ros::Buffer& tf_buffer)
      : frames_(nh, config_server),
        key_frame_map_(config_server),
        regis_factor_(prior_map_frames, config_server, tf_buffer),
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

      publisher_enable_ = config_server.get<bool>("publisher/enable", true);
      publisher_use_prediction_ = config_server.get<bool>("publisher/use_odom_prediction", true);
      publisher_max_prediction_gap_ = config_server.get<double>("publisher/max_prediction_gap", 1.0);
      map_frame_ = config_server.get<std::string>("ros/globalmap_frame", "map");
      odom_frame_ = config_server.get<std::string>("publisher/odom_frame", "camera_init");
      cloud_frame_ = config_server.get<std::string>("ros/cloud_frame", "body");

      reset_service_ = config_server.get<std::string>("frontend/reset_service", "/pointlio/reset");
      reset_timeout_ = std::max(0.1, config_server.get<double>("frontend/reset_timeout", 5.0));
      const int tracking_frame = std::max(1, config_server.get<int>("frontend/tracking_frame", 5));
      const int gicp_frame_num = std::max(1, config_server.get<int>("gicp/frame_num", 5));
      reset_settle_frames_ = std::min(tracking_frame,
                                      std::max(gicp_frame_num,
                                               config_server.get<int>("frontend/reset_settle_frames", 3)));
      if (!reset_service_.empty())
      {
        reset_client_ = nh.serviceClient<std_srvs::Trigger>(reset_service_, true);
      }
      odom_pub_ = nh.advertise<nav_msgs::Odometry>(
        config_server.get<std::string>("publisher/odometry_topic", "/localization/odometry"), queue_size);
      optimized_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>(
        "/localization/optimized_pose", queue_size);

      regis_freq_ = config_server_.get<int>("gicp/regis_freq",1);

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

    /**@brief 获取当前定位状态快照
     * **/
    LocalizationSnapshot snapshot() const
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      return snapshot_;
    }

    /**@brief 获取当前应对外输出的位姿
     * **/
    std::optional<Eigen::Matrix4d> currentOutputPose() const
    {
      return computeOutputPose();
    }

    FrontendFramesManager frames_;
    KeyFrameMap key_frame_map_;
    RegisFactor regis_factor_;
    GraphManager graph_manager_;

  private:
    /**@brief 复制当前定位状态快照
     * **/
    LocalizationState stateSnapshot() const
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      return state_;
    }

    /**@brief 读取当前定位状态
     * **/
    LocalizationStatus statusSnapshot() const
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      return state_.status;
    }

    bool tryMarkRelocalizationRequested()
    {
      std::lock_guard<std::mutex> lock(frontend_state_mutex_);
      if (frontend_session_state_.relocalization_requested)
      {
        return false;
      }
      frontend_session_state_.relocalization_requested = true;
      return true;
    }

    void setRelocalizationRequested(const bool requested)
    {
      std::lock_guard<std::mutex> lock(frontend_state_mutex_);
      frontend_session_state_.relocalization_requested = requested;
    }

    void clearRelocalizationResult()
    {
      std::lock_guard<std::mutex> lock(frontend_state_mutex_);
      frontend_session_state_.relocalization_done = false;
      frontend_session_state_.relocalization_success = false;
    }

    /**@brief 记录重定位状态，将重定位状态写入frontend_session_snapshot_中
     *@param success 重定位是否成功
     * **/
    void recordRelocalizationResult(const bool success)
    {
      frontend_session_snapshot_.write([success](FrontendSessionSnapshot& snapshot)
      {
        snapshot.relocalization_success = success;
        snapshot.relocalization_done = true;
        snapshot.relocalization_requested = false;
      });
    }

    std::pair<bool, bool> consumeRelocalizationResult()
    {
      std::lock_guard<std::mutex> lock(frontend_state_mutex_);
      const std::pair<bool, bool> result{frontend_session_state_.relocalization_done,
                                        frontend_session_state_.relocalization_success};
      frontend_session_state_.relocalization_done = false;
      return result;
    }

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
        last_frame_time_.store(ros::Time::now().toSec());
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

    /**@brief 获取优化后的位姿
     * **/
    std::optional<Eigen::Matrix4d> computeOutputPose() const
    {
      const LocalizationState state = stateSnapshot();
      if (state.status == LocalizationStatus::Initializing)
      {
        return std::nullopt;
      }
      if (state.status == LocalizationStatus::Suspect || state.status == LocalizationStatus::Lost)
      {
        return state.trusted_pose;
      }

      Keyframe latest;
      if (!key_frame_map_.getLatest(&latest))
      {
        return std::nullopt;
      }

      if (publisher_use_prediction_)
      {
        const auto odometry = frames_.latestOdometry();
        if (odometry && odometry->timestamp.toSec() > latest.timestamp)
        {
          const double gap = odometry->timestamp.toSec() - latest.timestamp;
          if (gap <= publisher_max_prediction_gap_)
          {
            return latest.optimized_pose * (latest.odom_pose.inverse() * odometry->pose);
          }
        }
      }
      return latest.optimized_pose;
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
        state_thread_ = std::thread(&LocalizationManager::stateLoop, this);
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
      state_condition_.notify_all();

      if (frontend_thread_.joinable()) frontend_thread_.join();
      if (registration_thread_.joinable()) registration_thread_.join();
      if (relocalization_thread_.joinable()) relocalization_thread_.join();
      if (optimization_thread_.joinable()) optimization_thread_.join();
      if (state_thread_.joinable()) state_thread_.join();
    }

    /**@brief 前端线程更新循环
     * **/
    void frontendLoop()
    {
      FrontendFrame frame; //最早入队的帧
      FrontendSessionSnapshot frontend_session_snapshot;
      frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
      {
        return frontend_session_snapshot = s;
      });
      while (!stopping_ && frontend_queue_.pop(frame))
      {
        if (frontend_session_snapshot.status != FrontendLifecycleStatus::Active)
        {
          continue;
        }
        const std::uint64_t generation = frontend_session_snapshot.generation;
        if (frame.epoch != frames_.currentEpoch() || !key_frame_map_.shouldCreateKeyframe(frame)) //从缓冲区里面获取最旧的帧，判断其代次与当前队列的代次是否相同，以及是否需要建关键帧，不需要就跳过
        {
          DX_LOG_INFO("frontend","can not create key frame");
          continue;
        }

        std::lock_guard<std::mutex> lock(backend_mutex_);
        frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
        {
          return frontend_session_snapshot = s;
        });
        if (frontend_session_snapshot.generation == generation || frame.epoch != frames_.currentEpoch())
        {
          continue;
        }

        Keyframe previous; //之前的最新关键帧
        const bool has_previous = key_frame_map_.getLatest(&previous);
        const int key = key_frame_map_.insert(frame); //插入当前的关键帧
        if (key < 0)
        {
          continue;
        }

        Keyframe current; //当前的最新关键帧
        if (has_previous && key_frame_map_.get(key, &current))
        {
          const Eigen::Matrix4d relative = previous.odom_pose.inverse() * current.odom_pose; //pre_body2init * init2cur_body
          DX_LOG_INFO("frontend","add odometry factor");
          graph_manager_.addOdometryFactor(previous.index, key, relative, odometryCovariance(), current.timestamp);

          const double dt = current.timestamp - previous.timestamp;
          if (dt > 1.0e-6)
          {
            speed_.store(relative.block<3, 1>(0, 3).norm() / dt);
            angular_speed_.store(std::abs(Eigen::AngleAxisd(relative.block<3, 3>(0, 0)).angle()) / dt);
          }
        }
        last_frame_time_.store(ros::Time::now().toSec());

        const int max_keyframes = config_server_.get<int>("localization/max_keyframes", 0);
        if (max_keyframes > 0)
        {
          key_frame_map_.retainLatest(static_cast<std::size_t>(max_keyframes));
        }

        registration_queue_.push(RegistrationRequest{key, generation});
      }
    }

    /**@brief 配准线程更新循环
     * **/
    void registrationLoop()
    {
      if (ros::Time::now() - last_regis_time_ < ros::Duration(1.0 / regis_freq_)) //限制配准频率
      {
        return;
      }
      last_regis_time_ = ros::Time::now();
      RegistrationRequest request;
      while (!stopping_ && registration_queue_.pop(request))
      {
        const int key = request.key;
        const std::uint64_t generation = request.generation;
        FrontendSessionSnapshot frontend_session_snapshot;
        frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot &s)
        {
          return frontend_session_snapshot = s;
        });
        if (frontend_session_snapshot.generation != generation)
        {
          continue;
        }

        Keyframe current;
        {
          std::lock_guard<std::mutex> backend_lock(backend_mutex_);
          frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
          {
            return frontend_session_snapshot = s;
          });
          if (generation != frontend_session_snapshot.generation || !key_frame_map_.get(key, &current) || !current.cloud)
          {
            continue;
          }
        }
        const auto source_cloud = current.cloud.load();
        if (!source_cloud || source_cloud->empty())
        {
          continue;
        }

        Eigen::Matrix4d measurement;
        Eigen::MatrixXd sqrt_information;
        RegistrationQuality quality;
        if (!regis_factor_.regisLocal(source_cloud, current.optimized_pose,
                                      measurement, sqrt_information, quality))
        {
          std::lock_guard<std::mutex> backend_lock(backend_mutex_);
          frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
          {
            return frontend_session_snapshot = s;
          });
          if (generation != frontend_session_snapshot.generation)
          {
            continue;
          }
          registration_fail_streak_.fetch_add(1);
          std::lock_guard<std::mutex> outcome_lock(registration_outcomes_mutex_);
          registration_outcomes_.push_back(RegistrationOutcome{generation, RegistrationOutcomeType::Failed});
          continue;
        }

        std::lock_guard<std::mutex> backend_lock(backend_mutex_);
        frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
          {
            return frontend_session_snapshot = s;
          });
        if (generation != frontend_session_snapshot.generation)
        {
          continue;
        }

        Keyframe current_now;
        const Eigen::Matrix4d current_pose =
          key_frame_map_.get(key, &current_now) ? current_now.optimized_pose : current.optimized_pose;
        const Eigen::Matrix4d residual = current_pose.inverse() * measurement;
        const double translation_residual = residual.block<3, 1>(0, 3).norm();
        const double rotation_residual = std::abs(Eigen::AngleAxisd(residual.block<3, 3>(0, 0)).angle());
        const double accept_translation = config_server_.get<double>("state_machine/accept_translation", 0.5);
        const double accept_rotation = config_server_.get<double>("state_machine/accept_rotation", 0.2);
        const bool consistent = translation_residual <= accept_translation && rotation_residual <= accept_rotation;

        registration_fail_streak_.store(0);
        {
          std::lock_guard<std::mutex> outcome_lock(registration_outcomes_mutex_);
          registration_outcomes_.push_back(RegistrationOutcome{
            generation, consistent ? RegistrationOutcomeType::Consistent : RegistrationOutcomeType::Conflict});
        }

        const LocalizationStatus status = statusSnapshot();
        const bool allow_correction = consistent &&
                                      (status == LocalizationStatus::Normal ||
                                       status == LocalizationStatus::ObsDegraded);
        if (allow_correction)
        {
          DX_LOG_INFO("registration","add registration factor");
          if (!graph_manager_.addRegisFactor(key, measurement, sqrt_information, current.timestamp))
          {
            DX_LOG_ERROR("registration", "add registration factor failed");
          }
        }
      }
    }

    /**@brief 重定位线程更新循环
     * **/
    void relocalizationLoop()
    {
      RecoveryRequest request;
      while (!stopping_ && relocalization_queue_.pop(request))
      {
        FrontendSessionSnapshot frontend_session_snapshot;
        frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot &s)
        {
          return frontend_session_snapshot = s;
        });
        std::uint64_t generation = frontend_session_snapshot.generation;
        const bool hard_reset = request.reset_frontend && !reset_service_.empty() &&
                                reset_client_.waitForExistence(ros::Duration(0.2));
        if (request.reset_frontend && !hard_reset)
        {
          DX_LOG_ERROR("relocalization","frontend reset service %s is unavailable, fallback to soft reset", reset_service_.c_str());
        }

        std::optional<std::vector<FrontendFrame>> tracking_source_frames;
        if (hard_reset)
        {
          {
            std::lock_guard<std::mutex> lock(backend_mutex_);
            generation = frontend_session_snapshot_.write(
              [](FrontendSessionSnapshot& s)
              {
                return ++s.generation;
              });

            graph_manager_.reset();
            key_frame_map_.clear();
            frontend_queue_.clear();
            registration_queue_.clear();
          }

          std_srvs::Trigger trigger;
          if (!reset_client_.call(trigger) || !trigger.response.success)
          {
            DX_LOG_ERROR("relocalization","failed to reset frontend via service {:s}", reset_service_.c_str());
            recordRelocalizationResult(false);
            continue;
          }
          frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
          {
            s.reset_applied = true;
            s.status = FrontendLifecycleStatus::AwaitingFreshFrames;
          });

          {
            std::lock_guard<std::mutex> lock(backend_mutex_);
            frames_.reset(ros::Time::now());
            frontend_queue_.clear();
          }

          tracking_source_frames = waitForFreshSnapshot(generation); //前端跟踪源帧
          if (!tracking_source_frames) //没有前端帧时记录重定位失败
          {
            recordRelocalizationResult(false);
            continue;
          }
          frontend_session_snapshot_.write([](FrontendSessionSnapshot &s)
          {
            s.status = FrontendLifecycleStatus::FreshFramesReady;
          }); //已有前端帧的情况，判定为硬重置成功
        }
        else //无需硬重置的情况
        {
          tracking_source_frames = frames_.captureLatest();
        }

        if (!tracking_source_frames || tracking_source_frames->empty())
        {
          recordRelocalizationResult(false);
          continue;
        }
        const FrontendFrame& reference = tracking_source_frames->back(); //最新的前端帧
        if (!reference.cloud_ptr || reference.cloud_ptr->empty())
        {
          recordRelocalizationResult(false);
          continue;
        }

        const std::vector<ScanContextCandidate> candidates =
          regis_factor_.searchCandidates(*reference.cloud_ptr, reference.timestamp);
        if (candidates.empty())
        {
          recordRelocalizationResult(false);
          continue;
        }

        Eigen::Matrix4d anchor_pose;
        Eigen::Matrix<double, 6, 6> anchor_covariance;
        int matched_prior_index = -1;
        if (!regis_factor_.regisPrior(*tracking_source_frames, candidates, tf_buffer_,
                                      anchor_pose, anchor_covariance, matched_prior_index))
        {
          recordRelocalizationResult(false);
          continue;
        }

        const bool frontend_already_reset = frontend_session_snapshot_.read(
          [](const FrontendSessionSnapshot& s)
          {
            return s.status != FrontendLifecycleStatus::Active;
          });
        bool success = false;
        {
          std::lock_guard<std::mutex> lock(backend_mutex_);
          const bool generation_matches = frontend_session_snapshot_.read(
            [generation](const FrontendSessionSnapshot& s)
            {
              return s.generation == generation;
            });
          if (generation_matches && frames_.currentEpoch() == reference.epoch)
          {
            frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
            {
              ++s.generation;
              s.status = FrontendLifecycleStatus::Suspended;
            });
            graph_manager_.reset();
            key_frame_map_.clear();
            if (request.mode == RecoveryMode::Full && !frontend_already_reset)
            {
              frames_.reset(reference.timestamp);
              frontend_queue_.clear();
            }
            registration_queue_.clear();

            FrontendFrame anchor_frame = reference;
            anchor_frame.epoch = frames_.currentEpoch();
            const int anchor_key = key_frame_map_.insert(anchor_frame, anchor_pose);
            if (anchor_key >= 0)
            {
              graph_manager_.addPriorFactor(anchor_key, anchor_pose, anchor_covariance, anchor_frame.timestamp.toSec());
              success = true;
            }

            if (success)
            {
              last_frame_time_.store(ros::Time::now().toSec());
              registration_fail_streak_.store(0);
              optimize_fail_streak_.store(0);
              speed_.store(0.0);
              angular_speed_.store(0.0);
              frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
              {
                s.status = FrontendLifecycleStatus::Active;
              });
            }
          }
        }
        recordRelocalizationResult(success);
      }
    }

    /**@brief 重置前端之后，按照规则获取新的前端帧数据
     *@param generation 当前会话的前端代次
     *@return 前端跟踪源帧
     * **/
    std::optional<std::vector<FrontendFrame>> waitForFreshSnapshot(const std::uint64_t generation)
    {
      const double deadline = ros::Time::now().toSec() + reset_timeout_; //重置前端后等待前端数据稳定下来的时间戳
      while (!stopping_)
      {
        if (!frontend_session_snapshot_.read(
          [generation](const FrontendSessionSnapshot& s)
          {
            return s.generation == generation;
          }))
        {
          return std::nullopt;
        }

        auto source_frames = frames_.captureLatest();
        if (source_frames && source_frames->back().epoch == frames_.currentEpoch() &&
            source_frames->size() >= static_cast<std::size_t>(reset_settle_frames_))
        {
          return source_frames;
        }

        if (ros::Time::now().toSec() >= deadline)
        {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      return std::nullopt;
    }

    /**@brief 优化线程更新循环
     * **/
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

        const std::uint64_t generation = frontend_session_snapshot_.read(
          [](const FrontendSessionSnapshot& s)
          {
            return s.generation;
          });
        if (!graph_manager_.optimize())
        {
          optimize_fail_streak_.fetch_add(1);
          continue;
        }
        optimize_fail_streak_.store(0);

        const std::vector<int> keys = key_frame_map_.indices();
        const auto poses = graph_manager_.getOptimizedPoses(keys);
        if (poses.empty())
        {
          continue;
        }

        std::lock_guard<std::mutex> session(backend_mutex_);
        if (!frontend_session_snapshot_.read(
          [generation](const FrontendSessionSnapshot& s)
          {
            return s.generation == generation;
          }))
        {
          continue;
        }
        DX_LOG_INFO("graph","update optimized pose");
        key_frame_map_.updateOptimizedPoses(poses);
      }
    }

    /**@brief 状态机线程：周期评估证据并做状态转移
     * **/
    void stateLoop()
    {
      const double hz = std::max(1.0, std::min(100.0, config_server_.get<double>("state_machine/timer_hz", 10.0)));
      const std::chrono::milliseconds period(static_cast<long long>(1000.0 / hz));

      while (!stopping_)
      {
        {
          std::unique_lock<std::mutex> lock(state_wait_mutex_);
          state_condition_.wait_for(lock, period, [this]() { return stopping_.load(); });
        }
        if (stopping_)
        {
          break;
        }
        updateState();
      }
    }

    /**@brief 状态更新
     * **/
    void updateState()
    {
      std::deque<RegistrationOutcome> pending_registration_outcomes;
      {
        std::lock_guard<std::mutex> lock(registration_outcomes_mutex_);
        pending_registration_outcomes.swap(registration_outcomes_);
      }

      const double now = ros::Time::now().toSec();
      const double max_speed = config_server_.get<double>("state_machine/max_speed", 3.0);
      const double max_angular_speed = config_server_.get<double>("state_machine/max_angular_speed", 2.0);
      const double frontend_timeout = config_server_.get<double>("state_machine/frontend_timeout", 0.5);
      const int conflicts_to_degraded = std::max(1, config_server_.get<int>("state_machine/conflicts_to_degraded", 1));
      const int conflicts_to_suspect = std::max(1, config_server_.get<int>("state_machine/conflicts_to_suspect", 3));
      const int registration_failures_to_suspect = std::max(1, config_server_.get<int>("state_machine/registration_failures_to_suspect", 3));
      const int lost_after_failures = std::max(1, config_server_.get<int>("state_machine/lost_after_failures", 3));
      const double backoff_base = std::max(0.0, config_server_.get<double>("state_machine/recovery_backoff", 1.0));
      const double backoff_max = std::max(backoff_base, config_server_.get<double>("state_machine/recovery_backoff_max", 10.0));

      const bool velocity_anomaly = speed_.load() > max_speed || angular_speed_.load() > max_angular_speed;
      const bool local_unreliable = registration_fail_streak_.load() >= registration_failures_to_suspect; //配准失败计数超过阈值
      const bool estimator_fault = optimize_fail_streak_.load() >= lost_after_failures;
      const bool frontend_fresh = last_frame_time_.load() > 0.0 &&
                                  (now - last_frame_time_.load()) <= frontend_timeout;

      LocalizationState state = stateSnapshot();
      LocalizationStatus status = state.status;
      const LocalizationStatus previous = status;
      const auto consumed_relocalization = consumeRelocalizationResult();
      const bool relocalization_done = consumed_relocalization.first;
      const bool relocalization_success = consumed_relocalization.second;
      const auto apply_registration_outcome = [&](const RegistrationOutcome& outcome)
      {
        std::lock_guard<std::mutex> backend_lock(backend_mutex_);
        if (!frontend_session_snapshot_.read(
          [&outcome](const FrontendSessionSnapshot& s)
          {
            return s.generation == outcome.generation;
          }))
        {
          return;
        }

        if (status == LocalizationStatus::Normal)
        {
          if (outcome.type == RegistrationOutcomeType::Conflict)
          {
            ++state.conflict_streak;
            if (state.conflict_streak >= conflicts_to_degraded)
            {
              status = LocalizationStatus::ObsDegraded;
            }
          }
          else
          {
            state.conflict_streak = 0;
            if (outcome.type == RegistrationOutcomeType::Consistent)
            {
              refreshTrustedPose(state);
            }
          }
        }
        else if (status == LocalizationStatus::ObsDegraded)
        {
          if (outcome.type == RegistrationOutcomeType::Consistent)
          {
            status = LocalizationStatus::Normal;
            state.conflict_streak = 0;
            refreshTrustedPose(state);
          }
          else if (outcome.type == RegistrationOutcomeType::Failed)
          {
            state.conflict_streak = 0;
          }
          else
          {
            ++state.conflict_streak;
            if (state.conflict_streak >= conflicts_to_suspect)
            {
              status = LocalizationStatus::Suspect;
            }
          }
        }
      };

      switch (status)
      {
        case LocalizationStatus::Initializing:
          DX_LOG_INFO("state","Initializing");
          if (relocalization_done && relocalization_success)
          {
            status = LocalizationStatus::Normal;
            state.resetTrackingCounters();
            refreshTrustedPose(state);
          }
          else
          {
            requestRecoveryIfDue(state, RecoveryMode::Full, false, now, backoff_base, backoff_max);
          }
          break;

        case LocalizationStatus::Normal:
          DX_LOG_INFO("state","Normal");
          DX_LOG_INFO("state","velocity_anomaly: {} ; local_unreliable: {} ; frontend_fresh: {}",velocity_anomaly,local_unreliable,frontend_fresh);
          if (velocity_anomaly || local_unreliable || !frontend_fresh)
          {
            status = LocalizationStatus::Suspect;
            state.conflict_streak = 0;
          }
          else if (pending_registration_outcomes.empty())
          {
            refreshTrustedPose(state);
          }
          else
          {
            for (const RegistrationOutcome& outcome : pending_registration_outcomes)
            {
              apply_registration_outcome(outcome);
            }
          }
          break;

        case LocalizationStatus::ObsDegraded:
          DX_LOG_INFO("state","ObsDegraded");
          if (velocity_anomaly || local_unreliable)
          {
            status = LocalizationStatus::Suspect;
          }
          else
          {
            for (const RegistrationOutcome& outcome : pending_registration_outcomes)
            {
              apply_registration_outcome(outcome);
            }
          }
          break;

        case LocalizationStatus::Suspect:
          DX_LOG_INFO("state","Suspect");
          if (relocalization_done && relocalization_success)
          {
            status = LocalizationStatus::Normal;
            state.resetTrackingCounters();
            refreshTrustedPose(state);
          }
          else
          {
            if (relocalization_done && !relocalization_success)
            {
              ++state.suspect_failures;
              ++state.recovery_attempts;
            }
            if (state.suspect_failures >= lost_after_failures || estimator_fault)
            {
              frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
              {
                s.reset_applied = false;
              });
              status = LocalizationStatus::Lost;
            }
            else
            {
              requestRecoveryIfDue(state, RecoveryMode::Light, false, now, backoff_base, backoff_max);
            }
          }
          break;

        case LocalizationStatus::Lost:
          DX_LOG_INFO("state","Lost");
          if (relocalization_done && relocalization_success)
          {
            status = LocalizationStatus::Normal;
            state.resetTrackingCounters();
            frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
            {
              s.reset_applied = false;
              s.status = FrontendLifecycleStatus::Active;
            });
            refreshTrustedPose(state);
          }
          else
          {
            if (relocalization_done && !relocalization_success)
            {
              ++state.recovery_attempts;
            }
            const bool reset_applied = frontend_session_snapshot_.read(
              [](const FrontendSessionSnapshot& s)
              {
                return s.reset_applied;
              });
            requestRecoveryIfDue(state, RecoveryMode::Full,
                                 !reset_applied && !reset_service_.empty(),
                                 now, backoff_base, backoff_max);
          }
          break;
      }

      state.status = status;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_ = state;
      }
      publishSnapshot(state, previous);
      publishPose();
      publishOptimizedPose();
    }

    /**@brief 在没有在途请求且距离上一次发起重定位的时刻之间的时间间隔超出指定时间时向重定位序列插入一条重定位请求
     * **/
    void requestRecoveryIfDue(LocalizationState& state, const RecoveryMode mode, const bool reset_frontend,
                              const double now, const double backoff_base, const double backoff_max)
    {
      if (!tryMarkRelocalizationRequested())
      {
        return;
      }

      const double backoff = std::min(backoff_max, backoff_base * static_cast<double>(std::max(1, state.recovery_attempts))); //再次发起重定位的时间间隔
      if (now < state.next_recovery_time)
      {
        setRelocalizationRequested(false);
        return;
      }

      clearRelocalizationResult();
      if (!relocalization_queue_.push(RecoveryRequest{mode, reset_frontend}))
      {
        setRelocalizationRequested(false);
        return;
      }
      state.next_recovery_time = now + backoff;
    }

    /**@brief 获取最新的受信任的位姿，写入状态快照
     * **/
    void refreshTrustedPose(LocalizationState& state) const
    {
      Keyframe latest;
      if (key_frame_map_.getLatest(&latest))
      {
        state.trusted_pose = latest.optimized_pose;
      }
    }

    void publishSnapshot(const LocalizationState& state, const LocalizationStatus previous)
    {
      Keyframe latest;
      const bool has_latest = key_frame_map_.getLatest(&latest);

      std::lock_guard<std::mutex> lock(state_mutex_);
      snapshot_.previous_state = previous;
      snapshot_.current_state = state.status;
      snapshot_.has_priori_map = config_server_.get<bool>("map/enable", true);
      snapshot_.enable_sc = config_server_.get<bool>("scan_context/enable", true);
      snapshot_.doubtful_count = state.conflict_streak;
      if (has_latest)
      {
        snapshot_.current_pose = matrixToPose(latest.optimized_pose);
      }
      if (state.trusted_pose)
      {
        snapshot_.recently_trusted_pose = matrixToPose(*state.trusted_pose);
      }
    }

    /**@brief 发布里程计话题以及tf变换
     * **/
    void publishPose()
    {
      if (!publisher_enable_)
      {
        return;
      }

      const auto body_pose = computeOutputPose();
      if (!body_pose)
      {
        return;
      }

      const ros::Time stamp = ros::Time::now();
      const auto odometry = frames_.latestOdometry();

      nav_msgs::Odometry odometry_msg{};
      odometry_msg.header.stamp = stamp;
      odometry_msg.header.frame_id = map_frame_;
      odometry_msg.child_frame_id = cloud_frame_;
      odometry_msg.pose.pose = matrixToPose(*body_pose);
      odom_pub_.publish(odometry_msg);

      std::string odom_frame = odom_frame_;
      if (odometry && !odometry->frame_id.empty())
      {
        odom_frame = odometry->frame_id;
      }

      Keyframe latest;
      if (!key_frame_map_.getLatest(&latest))
      {
        return;
      }
      const Eigen::Matrix4d map_to_odom = latest.optimized_pose * latest.odom_pose.inverse();
      if (!map_to_odom.allFinite())
      {
        return;
      }

      const geometry_msgs::Pose map_to_odom_pose = matrixToPose(map_to_odom);
      geometry_msgs::TransformStamped transform{};
      transform.header.stamp = stamp;
      transform.header.frame_id = map_frame_;
      transform.child_frame_id = odom_frame;
      transform.transform.translation.x = map_to_odom_pose.position.x;
      transform.transform.translation.y = map_to_odom_pose.position.y;
      transform.transform.translation.z = map_to_odom_pose.position.z;
      transform.transform.rotation = map_to_odom_pose.orientation;
      tf_broadcaster_.sendTransform(transform);
    }

    void publishOptimizedPose()
    {
      if (!publisher_enable_)
      {
        return;
      }

      Keyframe latest;
      if (!key_frame_map_.getLatest(&latest))
      {
        return;
      }

      const ros::Time stamp = ros::Time::now();
      geometry_msgs::PoseStamped message;
      message.header.stamp = stamp;
      message.header.frame_id = map_frame_;
      message.pose = matrixToPose(latest.optimized_pose);
      optimized_pose_pub_.publish(message);

      geometry_msgs::TransformStamped transform{};
      transform.header.stamp = stamp;
      transform.header.frame_id = map_frame_;
      transform.child_frame_id = "optimized_body";
      transform.transform.translation.x = message.pose.position.x;
      transform.transform.translation.y = message.pose.position.y;
      transform.transform.translation.z = message.pose.position.z;
      transform.transform.rotation = message.pose.orientation;
      tf_broadcaster_.sendTransform(transform);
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

    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    ros::Subscriber odometry_sub_;
    ros::Subscriber cloud_sub_;
    double sync_tolerance_ = 0.05;
    ros::Time last_regis_time_{};
    int regis_freq_{};

    ros::Publisher odom_pub_;
    ros::Publisher optimized_pose_pub_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    bool publisher_enable_ = true;
    bool publisher_use_prediction_ = true;
    double publisher_max_prediction_gap_ = 1.0;
    std::string map_frame_ = "map";
    std::string odom_frame_ = "camera_init";
    std::string cloud_frame_ = "body";

    ros::ServiceClient reset_client_;
    std::string reset_service_ = "/pointlio/reset";
    double reset_timeout_ = 5.0;
    int reset_settle_frames_ = 3;

    std::atomic<bool> stopping_{false};
    std::mutex backend_mutex_;

    mutable std::mutex frontend_state_mutex_;
    FrontendSessionSnapshot frontend_session_state_;
    SnapshotManager<FrontendSessionSnapshot> frontend_session_snapshot_;

    BoundedQueue<FrontendFrame> frontend_queue_;
    BoundedQueue<RegistrationRequest> registration_queue_;
    BoundedQueue<RecoveryRequest> relocalization_queue_;

    std::mutex registration_outcomes_mutex_;
    std::deque<RegistrationOutcome> registration_outcomes_;

    std::mutex optimization_mutex_;
    std::condition_variable optimization_condition_;
    bool optimization_dirty_ = false;

    std::atomic<int> registration_fail_streak_{0};
    std::atomic<int> optimize_fail_streak_{0};
    std::atomic<double> speed_{0.0};
    std::atomic<double> angular_speed_{0.0};
    std::atomic<double> last_frame_time_{0.0};

    mutable std::mutex state_mutex_;
    LocalizationState state_;
    LocalizationSnapshot snapshot_;
    std::mutex state_wait_mutex_;
    std::condition_variable state_condition_;

    std::thread frontend_thread_;
    std::thread registration_thread_;
    std::thread relocalization_thread_;
    std::thread optimization_thread_;
    std::thread state_thread_;
  };
}

#endif //DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
