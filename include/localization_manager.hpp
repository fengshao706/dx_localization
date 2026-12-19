//
// Created by root on 2026/11/29.
//

#ifndef DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#define DX_LOCALIZATION_LOCALIZATION_MANAGER_HPP
#include <ros/ros.h>
#include <geometry_msgs/Pose.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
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
    FrontendFramesManager(ros::NodeHandle& local_nh, ConfigServer& config_server);

    bool submitOdometry(const nav_msgs::Odometry& odometry);

    std::optional<FrontendFrame> submitCloud(const ros::Time& stamp,
                                             const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                             const double tolerance_seconds);

    /**@brief 从缓存的前端帧里捕获最近的一系列前端帧返回
     * **/
    std::optional<std::vector<FrontendFrame>> captureLatest();

    std::optional<Eigen::Matrix4d> poseAt(const double timestamp, const double tolerance_seconds) const;

    /**@brief 获取最新一条里程计样本
     * **/
    std::optional<OdomSample> latestOdometry() const;

  private:
    bool isAllowAcceptance(const FrontendFrame& frame) const;
    void appendLocked(const FrontendFrame& frame);
    bool tryAppendLocked(const FrontendFrame& frame);
    bool submitOdometryLocked(const nav_msgs::Odometry& odometry);
    std::optional<FrontendFrame> submitCloudLocked(const ros::Time& stamp,
                                                   const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                                   const double tolerance_seconds);
    static geometry_msgs::Pose matrixToPose(const Eigen::Matrix4d& matrix);
    static std::optional<Eigen::Matrix4d> poseToMatrix(const geometry_msgs::Pose& pose);
    std::optional<Eigen::Matrix4d> poseAtLocked(const double timestamp, const double tolerance_seconds) const;

    ros::NodeHandle& local_nh_;
    ConfigServer& config_server_;
    std::size_t history_frame_num_;
    std::size_t odom_history_num_;
    std::size_t tracking_frame_;
    std::optional<FrontendFrame> latest_frame_; //最新一帧通过校验的帧
    std::deque<FrontendFrame> frontend_frames_; //通过校验并添加的帧集合
    std::deque<OdomSample> odom_frames_; //里程计时间线，供 poseAt 反查/插值
    mutable std::mutex mutex_;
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
                        const tf2_ros::Buffer& tf_buffer);
    ~LocalizationManager();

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

    bool tryMarkRelocalizationRequested();
    void setRelocalizationRequested(const bool requested);
    void clearRelocalizationResult();
    /**@brief 记录重定位状态，将重定位状态写入frontend_session_snapshot_中
     *@param success 重定位是否成功
     * **/
    void recordRelocalizationResult(const bool success);
    std::pair<bool, bool> consumeRelocalizationResult();
    /**@brief 将收到的里程计消息给到前端模块
     * **/
    void onOdometry(const nav_msgs::OdometryConstPtr& msg);
    /**@brief 将前端去畸变点云给到前端队列模块
     * **/
    void onCloudBody(const sensor_msgs::PointCloud2ConstPtr& msg);
    /**@brief 构造里程计协方差
     * **/
    Eigen::Matrix<double, 6, 6> odometryCovariance() const;
    /**@brief 获取优化后的位姿
     * **/
    std::optional<Eigen::Matrix4d> computeOutputPose() const;
    /**@brief 添加新因子时，标记原优化数据为脏数据，即告知优化线程允许优化
     * **/
    void markOptimizationDirty();
    /**@brief 开启所有线程
     * **/
    void startWorkers();
    /**@brief 关闭所有线程
     * **/
    void stopWorkers();
    /**@brief 前端线程更新循环
     * **/
    void frontendLoop();
    /**@brief 配准线程更新循环
     * **/
    void registrationLoop();
    /**@brief 重定位线程更新循环
     * **/
    void relocalizationLoop();
    /**@brief 优化线程更新循环
     * **/
    void optimizationLoop();
    /**@brief 状态机线程：周期评估证据并做状态转移
     * **/
    void stateLoop();
    /**@brief 状态更新
     * **/
    void updateState();
    /**@brief 在没有在途请求且距离上一次发起重定位的时刻之间的时间间隔超出指定时间时向重定位序列插入一条重定位请求
     * **/
    void requestRecoveryIfDue(LocalizationState& state, const double now,
                              const double backoff_base, const double backoff_max);
    /**@brief 获取最新的受信任的位姿，写入状态快照
     * **/
    void refreshTrustedPose(LocalizationState& state) const;
    void publishSnapshot(const LocalizationState& state, const LocalizationStatus previous);
    /**@brief 发布里程计话题以及tf变换
     * **/
    void publishPose();
    void publishOptimizedPose();
    static geometry_msgs::Pose matrixToPose(const Eigen::Matrix4d& matrix);

    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    ros::Subscriber odometry_sub_;
    ros::Subscriber cloud_sub_;
    double sync_tolerance_ = 0.05;
    ros::Time last_regis_time_{};
    int regis_freq_{};
    double odom_trans_std_ = 0.05;
    double odom_rot_std_ = 0.02;
    int max_keyframes_ = 0;
    double accept_translation_ = 0.5;
    double accept_rotation_ = 0.2;
    double max_speed_ = 3.0;
    double max_angular_speed_ = 2.0;
    double frontend_timeout_ = 0.5;
    int conflicts_to_degraded_ = 1;
    int conflicts_to_suspect_ = 3;
    int registration_failures_to_suspect_ = 3;
    double backoff_base_ = 1.0;
    double backoff_max_ = 10.0;
    bool map_enable_ = true;
    bool scan_context_enable_ = true;

    ros::Publisher odom_pub_;
    ros::Publisher optimized_pose_pub_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    bool publisher_enable_ = true;
    bool publisher_use_prediction_ = true;
    double publisher_max_prediction_gap_ = 1.0;
    std::string map_frame_ = "map";
    std::string odom_frame_ = "camera_init";
    std::string cloud_frame_ = "body";

    std::atomic<bool> stopping_{false};
    std::mutex backend_mutex_;

    mutable std::mutex frontend_state_mutex_;
    FrontendSessionSnapshot frontend_session_state_;
    SnapshotManager<FrontendSessionSnapshot> frontend_session_snapshot_;

    BoundedQueue<FrontendFrame> frontend_queue_;
    BoundedQueue<RegistrationRequest> registration_queue_;
    BoundedQueue<bool> relocalization_queue_;

    std::mutex registration_outcomes_mutex_;
    std::deque<RegistrationOutcome> registration_outcomes_;

    std::mutex optimization_mutex_;
    std::condition_variable optimization_condition_;
    bool optimization_dirty_ = false;

    std::atomic<int> registration_fail_streak_{0};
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
