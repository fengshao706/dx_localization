//
// Created by root on 2026/11/29.
//

#include "localization_manager.hpp"

#include <geometry_msgs/PoseStamped.h>
#include <pcl_conversions/pcl_conversions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "common/logging.hpp"

namespace dx_localization
{
  FrontendFramesManager::FrontendFramesManager(ros::NodeHandle& local_nh, ConfigServer& config_server)
    : local_nh_(local_nh),
      config_server_(config_server),
      history_frame_num_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/history_frame_num", 10)))),
      odom_history_num_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/odom_history_num", 200)))),
      tracking_frame_(static_cast<std::size_t>(std::max(1, config_server.get<int>("frontend/tracking_frame", 5))))
  {
  }

  bool FrontendFramesManager::isAllowAcceptance(const FrontendFrame& frame) const
  {
    if (!std::isfinite(frame.timestamp.toSec()) ||
        !frame.cloud_ptr || frame.cloud_ptr->empty())
    {
      return false;
    }
    return !latest_frame_.has_value() || frame.timestamp >= latest_frame_->timestamp;
  }

  void FrontendFramesManager::appendLocked(const FrontendFrame& frame)
  {
    latest_frame_ = frame;

    if (!frontend_frames_.empty() &&
        frame.timestamp.toSec() + 1.0e-3 < frontend_frames_.back().timestamp.toSec())
    {
      frontend_frames_.clear();
    }
    frontend_frames_.push_back(frame);
    while (frontend_frames_.size() > history_frame_num_) {
      frontend_frames_.pop_front();
    }
  }

  bool FrontendFramesManager::tryAppendLocked(const FrontendFrame& frame)
  {
    if (!isAllowAcceptance(frame))
    {
      return false;
    }
    appendLocked(frame);
    return true;
  }

  bool FrontendFramesManager::submitOdometryLocked(const nav_msgs::Odometry& odometry)
  {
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

  std::optional<FrontendFrame> FrontendFramesManager::submitCloudLocked(const ros::Time& stamp,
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
    frame.cloud_ptr = cloud;
    frame.odometry.header.stamp = stamp;
    frame.odometry.pose.pose = matrixToPose(*pose);
    frame.camera_init2body = frame.odometry.pose.pose;

    if (!tryAppendLocked(frame))
    {
      return std::nullopt;
    }
    return frame;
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
    return submitOdometryLocked(odometry);
  }

  std::optional<FrontendFrame> FrontendFramesManager::submitCloud(const ros::Time& stamp,
                                                                  const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                                                  const double tolerance_seconds)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return submitCloudLocked(stamp, cloud, tolerance_seconds);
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
    return poseAtLocked(timestamp, tolerance_seconds);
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

  std::optional<Eigen::Matrix4d> FrontendFramesManager::poseAtLocked(const double timestamp,
                                                                     const double tolerance_seconds) const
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

  LocalizationManager::LocalizationManager(ros::NodeHandle& nh, ConfigServer& config_server,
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
    odom_trans_std_ = config_server.get<double>("frontend/odom_trans_std", 0.05);
    odom_rot_std_ = config_server.get<double>("frontend/odom_rot_std", 0.02);
    max_keyframes_ = config_server.get<int>("localization/max_keyframes", 0);
    accept_translation_ = config_server.get<double>("state_machine/accept_translation", 0.5);
    accept_rotation_ = config_server.get<double>("state_machine/accept_rotation", 0.2);
    max_speed_ = config_server.get<double>("state_machine/max_speed", 3.0);
    max_angular_speed_ = config_server.get<double>("state_machine/max_angular_speed", 2.0);
    frontend_timeout_ = config_server.get<double>("state_machine/frontend_timeout", 0.5);
    conflicts_to_degraded_ = std::max(1, config_server.get<int>("state_machine/conflicts_to_degraded", 1));
    conflicts_to_suspect_ = std::max(1, config_server.get<int>("state_machine/conflicts_to_suspect", 3));
    registration_failures_to_suspect_ = std::max(1, config_server.get<int>("state_machine/registration_failures_to_suspect", 3));
    backoff_base_ = std::max(0.0, config_server.get<double>("state_machine/recovery_backoff", 1.0));
    backoff_max_ = std::max(backoff_base_, config_server.get<double>("state_machine/recovery_backoff_max", 10.0));
    map_enable_ = config_server.get<bool>("map/enable", true);
    scan_context_enable_ = config_server.get<bool>("scan_context/enable", true);

    publisher_enable_ = config_server.get<bool>("publisher/enable", true);
    publisher_use_prediction_ = config_server.get<bool>("publisher/use_odom_prediction", true);
    publisher_max_prediction_gap_ = config_server.get<double>("publisher/max_prediction_gap", 1.0);
    map_frame_ = config_server.get<std::string>("ros/globalmap_frame", "map");
    odom_frame_ = config_server.get<std::string>("publisher/odom_frame", "camera_init");
    cloud_frame_ = config_server.get<std::string>("ros/cloud_frame", "body");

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

  LocalizationManager::~LocalizationManager()
  {
    odometry_sub_.shutdown();
    cloud_sub_.shutdown();
    stopWorkers();
  }

  bool LocalizationManager::tryMarkRelocalizationRequested()
  {
    std::lock_guard<std::mutex> lock(frontend_state_mutex_);
    if (frontend_session_state_.relocalization_requested)
    {
      return false;
    }
    frontend_session_state_.relocalization_requested = true;
    return true;
  }

  void LocalizationManager::setRelocalizationRequested(const bool requested)
  {
    std::lock_guard<std::mutex> lock(frontend_state_mutex_);
    frontend_session_state_.relocalization_requested = requested;
  }

  void LocalizationManager::clearRelocalizationResult()
  {
    std::lock_guard<std::mutex> lock(frontend_state_mutex_);
    frontend_session_state_.relocalization_done = false;
    frontend_session_state_.relocalization_success = false;
  }

  void LocalizationManager::recordRelocalizationResult(const bool success)
  {
    frontend_session_snapshot_.write([success](FrontendSessionSnapshot& snapshot)
    {
      snapshot.relocalization_success = success;
      snapshot.relocalization_done = true;
      snapshot.relocalization_requested = false;
    });
  }

  std::pair<bool, bool> LocalizationManager::consumeRelocalizationResult()
  {
    std::lock_guard<std::mutex> lock(frontend_state_mutex_);
    const std::pair<bool, bool> result{frontend_session_state_.relocalization_done,
                                      frontend_session_state_.relocalization_success};
    frontend_session_state_.relocalization_done = false;
    return result;
  }

  void LocalizationManager::onOdometry(const nav_msgs::OdometryConstPtr& msg)
  {
    frames_.submitOdometry(*msg);
  }

  void LocalizationManager::onCloudBody(const sensor_msgs::PointCloud2ConstPtr& msg)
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

  Eigen::Matrix<double, 6, 6> LocalizationManager::odometryCovariance() const
  {
    const double trans_var = odom_trans_std_ * odom_trans_std_;
    const double rot_var = odom_rot_std_ * odom_rot_std_;

    Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Zero();
    covariance(0, 0) = covariance(1, 1) = covariance(2, 2) = trans_var;
    covariance(3, 3) = covariance(4, 4) = covariance(5, 5) = rot_var;
    return covariance;
  }

  std::optional<Eigen::Matrix4d> LocalizationManager::computeOutputPose() const
  {
    const LocalizationState state = stateSnapshot();
    if (state.status == LocalizationStatus::Initializing)
    {
      return std::nullopt;
    }
    if (state.status == LocalizationStatus::Suspect)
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

  void LocalizationManager::markOptimizationDirty()
  {
    {
      std::lock_guard<std::mutex> lock(optimization_mutex_);
      optimization_dirty_ = true;
    }
    optimization_condition_.notify_one();
  }

  void LocalizationManager::startWorkers()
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

  void LocalizationManager::stopWorkers()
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

  void LocalizationManager::frontendLoop()
  {
    FrontendFrame frame; //最早入队的帧
    FrontendSessionSnapshot frontend_session_snapshot;
    frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
    {
      return frontend_session_snapshot = s;
    });
    while (!stopping_ && frontend_queue_.pop(frame))
    {
      const std::uint64_t generation = frontend_session_snapshot.generation;
      if (!key_frame_map_.shouldCreateKeyframe(frame)) //从缓冲区里面获取最旧的帧，判断是否需要建关键帧，不需要就跳过
      {
        DX_LOG_INFO("frontend","can not create key frame");
        continue;
      }

      std::lock_guard<std::mutex> lock(backend_mutex_);
      frontend_session_snapshot_.read([&frontend_session_snapshot](const FrontendSessionSnapshot& s)
      {
        return frontend_session_snapshot = s;
      });
      if (frontend_session_snapshot.generation == generation)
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

      if (max_keyframes_ > 0)
      {
        key_frame_map_.retainLatest(static_cast<std::size_t>(max_keyframes_));
      }

      registration_queue_.push(RegistrationRequest{key, generation});
    }
  }

  void LocalizationManager::registrationLoop()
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
      const bool consistent = translation_residual <= accept_translation_ && rotation_residual <= accept_rotation_;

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

  void LocalizationManager::relocalizationLoop()
  {
    bool request;
    while (!stopping_ && relocalization_queue_.pop(request))
    {
      const std::uint64_t generation = frontend_session_snapshot_.read(
        [](const FrontendSessionSnapshot& s)
        {
          return s.generation;
        });

      const auto tracking_source_frames = frames_.captureLatest();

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

      bool success = false;
      {
        std::lock_guard<std::mutex> lock(backend_mutex_);
        const bool generation_matches = frontend_session_snapshot_.read(
          [generation](const FrontendSessionSnapshot& s)
          {
            return s.generation == generation;
          });
        if (generation_matches)
        {
          frontend_session_snapshot_.write([](FrontendSessionSnapshot& s)
          {
            ++s.generation;
          });
          graph_manager_.reset();
          key_frame_map_.clear();
          registration_queue_.clear();

          const int anchor_key = key_frame_map_.insert(reference, anchor_pose);
          if (anchor_key >= 0)
          {
            graph_manager_.addPriorFactor(anchor_key, anchor_pose, anchor_covariance, reference.timestamp.toSec());
            success = true;
          }

          if (success)
          {
            last_frame_time_.store(ros::Time::now().toSec());
            registration_fail_streak_.store(0);
            speed_.store(0.0);
            angular_speed_.store(0.0);
          }
        }
      }
      recordRelocalizationResult(success);
    }
  }

  void LocalizationManager::optimizationLoop()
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
        continue;
      }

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

  void LocalizationManager::stateLoop()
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

  void LocalizationManager::updateState()
  {
    std::deque<RegistrationOutcome> pending_registration_outcomes;
    {
      std::lock_guard<std::mutex> lock(registration_outcomes_mutex_);
      pending_registration_outcomes.swap(registration_outcomes_);
    }

    const double now = ros::Time::now().toSec();
    const bool velocity_anomaly = speed_.load() > max_speed_ || angular_speed_.load() > max_angular_speed_;
    const bool local_unreliable = registration_fail_streak_.load() >= registration_failures_to_suspect_; //配准失败计数超过阈值
    const bool frontend_fresh = last_frame_time_.load() > 0.0 &&
                                (now - last_frame_time_.load()) <= frontend_timeout_;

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
          if (state.conflict_streak >= conflicts_to_degraded_)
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
          if (state.conflict_streak >= conflicts_to_suspect_)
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
          requestRecoveryIfDue(state, now, backoff_base_, backoff_max_);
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
            ++state.recovery_attempts;
          }
          requestRecoveryIfDue(state, now, backoff_base_, backoff_max_);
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

  void LocalizationManager::requestRecoveryIfDue(LocalizationState& state, const double now,
                                                 const double backoff_base, const double backoff_max)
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
    if (!relocalization_queue_.push(true))
    {
      setRelocalizationRequested(false);
      return;
    }
    state.next_recovery_time = now + backoff;
  }

  void LocalizationManager::refreshTrustedPose(LocalizationState& state) const
  {
    Keyframe latest;
    if (key_frame_map_.getLatest(&latest))
    {
      state.trusted_pose = latest.optimized_pose;
    }
  }

  void LocalizationManager::publishSnapshot(const LocalizationState& state, const LocalizationStatus previous)
  {
    Keyframe latest;
    const bool has_latest = key_frame_map_.getLatest(&latest);

    std::lock_guard<std::mutex> lock(state_mutex_);
    snapshot_.previous_state = previous;
    snapshot_.current_state = state.status;
    snapshot_.has_priori_map = map_enable_;
    snapshot_.enable_sc = scan_context_enable_;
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

  void LocalizationManager::publishPose()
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

  void LocalizationManager::publishOptimizedPose()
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

  geometry_msgs::Pose LocalizationManager::matrixToPose(const Eigen::Matrix4d& matrix)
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
}
