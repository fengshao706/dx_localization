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
#include "manager/frontend_manager.hpp"

namespace dx_localization
{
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

    /**@brief 获取当前应对外输出的位姿
     * **/
    std::optional<Eigen::Matrix4d> currentOutputPose() const;

    FrontendFramesManager frames_;
    KeyFrameMap key_frame_map_;
    RegisFactor regis_factor_;
    GraphManager graph_manager_;

  private:
    /**@brief 记录重定位状态，将重定位状态写入frontend_session_snapshot_中
     *@param success 重定位是否成功
     * **/
    void recordRelocalizationResult(const bool success);

    /**@brief 读取并消费一次重定位结果
     * **/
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
    ros::Publisher localization_result_pub_;
    ros::Publisher slam_odometry_pub_;
    bool publisher_enable_ = true;
    bool publisher_use_prediction_ = true;
    double publisher_max_prediction_gap_ = 1.0;
    std::string map_frame_ = "map";
    std::string odom_frame_ = "camera_init";
    std::string cloud_frame_ = "body";
    std::string localization_topic_ = "/shinji/result";
    std::string slam_odometry_topic_ = "/slam/odometry";

    std::atomic<bool> stopping_{false};
    std::mutex backend_mutex_;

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

    SnapshotManager<LocalizationState> state_;
    SnapshotManager<LocalizationSnapshot> snapshot_;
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
