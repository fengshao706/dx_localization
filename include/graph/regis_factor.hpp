//
// Created by root on 2026/11/27.
//

#ifndef DX_LOCALIZATION_REGIS_FACTOR_HPP
#define DX_LOCALIZATION_REGIS_FACTOR_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ros/ros.h>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <pcl/common/transforms.h>
#include <pcl/filters/crop_box.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <small_gicp/registration/registration_helper.hpp>
#include <Scancontext/Scancontext.h>

#include "common/config_server.hpp"
#include "common/logging.hpp"
#include "common/tools.hpp"
#include "common/types.hpp"

namespace dx_localization
{
  class RegisFactor
  {
  public:
    RegisFactor(std::vector<PriorMapFrame>& prior_map_frames, ConfigServer& config_server,
                const tf2_ros::Buffer& tf_buffer)
      : prior_map_frames_(prior_map_frames), config_server_(config_server), tf_buffer_(tf_buffer)
    {
      ros::NodeHandle nh;
      regis_source_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/localization/regis_source", 1);
      regis_target_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/localization/regis_target", 1);
    }

    bool initialize()
    {
      if (!config_server_.get<bool>("gicp/enable", true))
      {
        return false;
      }

      setting_.type = small_gicp::RegistrationSetting::GICP;
      setting_.downsampling_resolution = config_server_.get<double>("gicp/downsampling_resolution", setting_.downsampling_resolution);
      setting_.max_correspondence_distance = config_server_.get<double>("gicp/max_correspondence_distance", setting_.max_correspondence_distance);
      setting_.max_iterations = config_server_.get<int>("gicp/max_iterations", setting_.max_iterations);
      setting_.num_threads = config_server_.get<int>("gicp/num_threads", setting_.num_threads);
      setting_.rotation_eps = config_server_.get<double>("gicp/rotation_eps", setting_.rotation_eps);
      setting_.translation_eps = config_server_.get<double>("gicp/translation_eps", setting_.translation_eps);
      setting_.verbose = config_server_.get<bool>("gicp/verbose", setting_.verbose);

      initialized_ = true;
      return true;
    }

    /**@brief 用 Scan Context 在先验关键帧描述子里检索候选
     *@param cloud 当前帧点云
     *@return 按SC距离升序的候选数组
     * **/
    std::vector<ScanContextCandidate> searchCandidates(const pcl::PointCloud<pcl::PointXYZI>& cloud,
                                                       const ros::Time& stamp = ros::Time(0)) const
    {
      std::vector<ScanContextCandidate> result;
      if (cloud.empty() || prior_map_frames_.empty())
      {
        DX_LOG_ERROR("relocalization", "scan context search skipped cloud_empty={} prior_frames={}",
                     cloud.empty(), prior_map_frames_.size());
        return result;
      }

      const int top_k = std::max(1, config_server_.get<int>("scan_context/top_k", 5));
      const double threshold = config_server_.get<double>("scan_context/dist_threshold", 0.5);
      const double yaw_sign = config_server_.get<double>("scan_context/yaw_sign", -1.0);

      SCManager sc_manager;
      pcl::PointCloud<pcl::PointXYZI>::Ptr leveled = alignRollPitchToWorld(cloud, config_server_, tf_buffer_, stamp);
      if (!leveled)
      {
        DX_LOG_WARN("relocalization", "scan context leveling at stamp {:.6f} failed; retry with latest TF",
                    stamp.toSec());
        leveled = alignRollPitchToWorld(cloud, config_server_, tf_buffer_, ros::Time(0));
      }
      if (!leveled)
      {
        DX_LOG_WARN("relocalization", "scan context leveling failed; fallback to raw body cloud");
      }
      pcl::PointCloud<SCPointType> scan = leveled ? *leveled : cloud;
      Eigen::MatrixXd current_descriptor = sc_manager.makeScancontext(scan);
      DX_LOG_DEBUG("relocalization", "scan context search prior_frames={} descriptor={}x{} top_k={} threshold={} yaw_sign={}",
                   prior_map_frames_.size(), current_descriptor.rows(), current_descriptor.cols(),
                   top_k, threshold, yaw_sign);
      DX_LOG_DEBUG("relocalization", "scan context query min={:.4f} max={:.4f} mean={:.4f} nonzero={}",
                   current_descriptor.minCoeff(), current_descriptor.maxCoeff(), current_descriptor.mean(),
                   (current_descriptor.array() != 0.0).count());

      std::size_t evaluated = 0;
      std::size_t nonfinite = 0;
      std::size_t empty_prior = 0;
      double best_distance = std::numeric_limits<double>::infinity();
      int best_index = -1;
      for (std::size_t i = 0; i < prior_map_frames_.size(); ++i)
      {
        if (prior_map_frames_[i].descriptor.size() == 0)
        {
          ++empty_prior;
          continue;
        }
        Eigen::MatrixXd prior_descriptor = prior_map_frames_[i].descriptor;
        const std::pair<double, int> distance_yaw = sc_manager.distanceBtnScanContext(current_descriptor, prior_descriptor);
        const double distance = distance_yaw.first;
        DX_LOG_INFO("relocalization","sc distance is {:.4f}",distance);
        ++evaluated;
        if (!std::isfinite(distance))
        {
          ++nonfinite;
          continue;
        }
        if (distance < best_distance)
        {
          best_distance = distance;
          best_index = static_cast<int>(i);
        }
        if (distance > threshold)
        {
          continue;
        }

        ScanContextCandidate candidate;
        candidate.index = static_cast<int>(i);
        candidate.distance = distance;
        candidate.yaw = yaw_sign * static_cast<double>(distance_yaw.second) * sc_manager.PC_UNIT_SECTORANGLE * M_PI / 180.0;
        result.push_back(candidate);
      }

      std::sort(result.begin(), result.end(), [](const ScanContextCandidate& a, const ScanContextCandidate& b) {
        return a.distance < b.distance;
      });
      if (result.size() > static_cast<std::size_t>(top_k))
      {
        result.resize(static_cast<std::size_t>(top_k));
      }
      DX_LOG_INFO("relocalization",
                   "scan context candidates={} best_distance={:.4f} best_index={} evaluated={} nonfinite={} empty_prior={} threshold={}",
                   result.size(), best_distance, best_index, evaluated, nonfinite, empty_prior, threshold);
      for (std::size_t i = 0; i < result.size() && i < 3; ++i)
      {
        DX_LOG_INFO("relocalization", "candidate[{}] index={} distance={:.4f} yaw={:.4f}",
                     i, result[i].index, result[i].distance, result[i].yaw);
      }
      return result;
    }

    /**@brief 初始化和恢复时的重定位配准
     *@param frontend_frames 前端帧数组对象
     *@param candidates 由SC检索出来的候选先验帧（含 yaw）
     *@param tf_buffer tf_buffer引用对象
     *@param anchor_pose 输出的锚点位姿
     *@param anchor_covariance 输出的锚点协方差
     *@param anchor_index 最终选中的先验帧下标
     *@return 配准成功时为true
     * **/
    bool regisPrior(const std::vector<FrontendFrame>& frontend_frames,
                    const std::vector<ScanContextCandidate>& candidates,
                    const tf2_ros::Buffer& tf_buffer,
                    Eigen::Matrix4d& anchor_pose,
                    Eigen::Matrix<double, 6, 6>& anchor_covariance,
                    int& anchor_index)
    {
      anchor_pose = Eigen::Matrix4d::Identity();
      anchor_covariance.setZero();
      anchor_index = -1;

      if (!initialized_)
      {
        ROS_WARN("RegisFactor not initialized");
        return false;
      }

      const int frame_num = std::max(1, config_server_.get<int>("gicp/frame_num", 5));
      if (static_cast<int>(frontend_frames.size()) < frame_num)
      {
        ROS_WARN("Not enough frontend frames: %zu < %d", frontend_frames.size(), frame_num);
        return false;
      }
      if (candidates.empty())
      {
        ROS_WARN("No scan context candidates for anchor registration");
        return false;
      }

      const int num_neighbors = config_server_.get<int>("gicp/num_neighbors", 20);
      const double min_inlier_ratio = config_server_.get<double>("gicp/min_inlier_ratio", 0.5);
      const double rmse_tolerance = config_server_.get<double>("gicp/rmse_tolerance", 1.0e-3);
      const double eigenvalue_tolerance = config_server_.get<double>("gicp/eigenvalue_tolerance", 0.05);
      const double condition_tolerance = config_server_.get<double>("gicp/condition_tolerance", 0.1);

      const std::size_t begin = frontend_frames.size() - static_cast<std::size_t>(frame_num);
      const FrontendFrame& reference = frontend_frames.back();

      Eigen::Isometry3d reference_pose; //参考帧位姿
      if (!poseToIsometry(reference.odometry.pose.pose, reference_pose))
      {
        ROS_WARN("Invalid reference pose");
        return false;
      }

      pcl::PointCloud<pcl::PointXYZI>::Ptr merged(new pcl::PointCloud<pcl::PointXYZI>());
      for (std::size_t i = begin; i < frontend_frames.size(); ++i)
      {
        const FrontendFrame& frame = frontend_frames[i];
        if (!frame.cloud_ptr || frame.cloud_ptr->empty())
        {
          ROS_WARN("Frontend frame %zu has empty cloud", i);
          return false;
        }

        Eigen::Isometry3d pose; //前端里程计位姿
        if (!poseToIsometry(frame.odometry.pose.pose, pose))
        {
          ROS_WARN("Frontend frame %zu has invalid pose", i);
          return false;
        }

        const Eigen::Isometry3d relative = reference_pose.inverse() * pose;
        pcl::PointCloud<pcl::PointXYZI> transformed;
        pcl::transformPointCloud(*frame.cloud_ptr, transformed, relative.matrix().cast<float>());
        *merged += transformed;
      }

      if (merged->empty())
      {
        ROS_WARN("Merged frontend cloud is empty");
        return false;
      }

      pcl::PointCloud<pcl::PointXYZI>::Ptr source = cropVehicleBody(merged, reference.timestamp, tf_buffer);
      if (!source)
      {
        ROS_WARN("Cropbox filtering failed");
        return false;
      }

      Eigen::Matrix4d level2body = Eigen::Matrix4d::Identity();
      pcl::PointCloud<pcl::PointXYZI>::Ptr leveled_source =
        alignRollPitchToWorld(*source, config_server_, tf_buffer_, reference.timestamp, true, &level2body);
      if (!leveled_source)
      {
        DX_LOG_WARN("relocalization", "level TF at reference stamp {:.6f} unavailable; retry with latest TF",
                    reference.timestamp.toSec());
        leveled_source = alignRollPitchToWorld(*source, config_server_, tf_buffer_, ros::Time(0), true, &level2body);
      }
      if (!leveled_source)
      {
        DX_LOG_ERROR("relocalization", "failed to level source cloud for anchor registration");
        return false;
      }
      source = leveled_source;

      {
        const Eigen::Matrix3d R_level = level2body.block<3, 3>(0, 0);
        const double roll = std::atan2(R_level(2, 1), R_level(2, 2));
        const double pitch = std::asin(std::clamp(-R_level(2, 0), -1.0, 1.0));
        const double yaw = std::atan2(R_level(1, 0), R_level(0, 0));
        DX_LOG_INFO("relocalization", "anchor level transform rpy(deg)=({:.2f},{:.2f},{:.2f}) stamp={:.6f}",
                    roll * 180.0 / M_PI, pitch * 180.0 / M_PI, yaw * 180.0 / M_PI, reference.timestamp.toSec());
      }

      if (source->size() <= static_cast<std::size_t>(num_neighbors))
      {
        ROS_WARN("Too few points after crop: %zu", source->size());
        return false;
      }

      std::pair<small_gicp::PointCloud::Ptr, std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>> source_preprocessed;
      try
      {
        source_preprocessed = small_gicp::preprocess_points(toPointVector(*source), setting_.downsampling_resolution,
                                                            num_neighbors, setting_.num_threads);
      }
      catch (const std::exception& ex)
      {
        ROS_WARN("Source preprocessing failed: %s", ex.what());
        return false;
      }
      if (!source_preprocessed.first || source_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
      {
        ROS_WARN("Source cloud too small after downsampling");
        return false;
      }

      std::pair<small_gicp::PointCloud::Ptr,
                std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>> target_preprocessed;
      bool found = false;
      AnchorQuality best_quality;
      for (const ScanContextCandidate& candidate : candidates)
      {
        const int index = candidate.index;
        if (index < 0 || index >= static_cast<int>(prior_map_frames_.size()))
        {
          ROS_WARN("Invalid candidate index %d", index);
          continue;
        }
        const PriorMapFrame& prior = prior_map_frames_[index];
        if (prior.local_map.empty())
        {
          continue;
        }

        small_gicp::RegistrationResult result;
        Eigen::Isometry3d init = Eigen::Isometry3d::Identity();
        try
        {
          target_preprocessed = small_gicp::preprocess_points(toPointVector(prior.local_map), setting_.downsampling_resolution,
                                                              num_neighbors, setting_.num_threads);
          if (!target_preprocessed.first || target_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
          {
            continue;
          }
          if (std::isfinite(candidate.yaw))
          {
            init.linear() = Eigen::AngleAxisd(candidate.yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
          }
          result = small_gicp::align(*target_preprocessed.first, *source_preprocessed.first, *target_preprocessed.second,
                                     init, setting_);
        }
        catch (const std::exception& ex)
        {
          ROS_WARN("GICP failed for candidate %d: %s", index, ex.what());
          continue;
        }

        if (regis_source_pub_ && regis_source_pub_.getNumSubscribers() > 0)
        {
          sensor_msgs::PointCloud2 message;
          pcl::toROSMsg(*source, message);
          message.header.stamp = ros::Time::now();
          message.header.frame_id = config_server_.get<std::string>("ros/cloud_frame", "body");
          regis_source_pub_.publish(message);
        }
        if (regis_target_pub_ && regis_target_pub_.getNumSubscribers() > 0)
        {
          const Eigen::Matrix4f body_from_target =
            init.inverse().matrix().cast<float>();
          pcl::PointCloud<pcl::PointXYZI>::Ptr target_in_body(new pcl::PointCloud<pcl::PointXYZI>());
          pcl::transformPointCloud(prior.local_map, *target_in_body, body_from_target);
          sensor_msgs::PointCloud2 message;
          pcl::toROSMsg(*target_in_body, message);
          message.header.stamp = ros::Time::now();
          message.header.frame_id = config_server_.get<std::string>("ros/cloud_frame", "body");
          regis_target_pub_.publish(message);
        }

        if (!result.converged)
        {
          DX_LOG_ERROR("relocalization","gicp not converged");
          continue;
        }

        Eigen::Matrix<double, 6, 6> covariance;
        double min_eigenvalue = 0.0;
        double condition = 0.0;
        if (!validateAnchorObservability(result, covariance, min_eigenvalue, condition))
        {
          continue;
        }

        AnchorQuality quality;
        quality.rmse = calculateGeometricRmse(result, *source_preprocessed.first, *target_preprocessed.second);
        if (!std::isfinite(quality.rmse))
        {
          continue;
        }
        quality.min_eigenvalue = min_eigenvalue;
        quality.condition = condition;
        quality.inlier_ratio = static_cast<double>(result.num_inliers) / static_cast<double>(source_preprocessed.first->size());

        const bool selected = shouldReplaceAnchor(quality, best_quality, found, min_inlier_ratio, rmse_tolerance,
                                                  eigenvalue_tolerance, condition_tolerance);
        if (selected)
        {
          found = true;
          best_quality = quality;
          anchor_index = index;

          const Eigen::Matrix4d anchor_leveled = (prior.pose * result.T_target_source).matrix();
          anchor_pose = anchor_leveled * level2body;
          anchor_covariance = rotateCovarianceToBodyFrame(
            toTranslationFirstCovariance(covariance), level2body.block<3, 3>(0, 0));
        }
      }

      if (!found)
      {
        ROS_WARN("Anchor registration failed for all candidates");
        return false;
      }

      if (!anchor_pose.allFinite())
      {
        return false;
      }
      DX_LOG_INFO("relocalization","regis prior success");
      return true;
    }

    /**@brief 运行时局部配准：当前关键帧点云与目标子图
     *@param source_cloud 当前关键帧点云（当前 sensor 系）
     *@param initial_pose 初始位姿
     *@param measurement 配准得到的位姿
     *@param sqrt_information 位姿残差的加权矩阵
     *@param quality 输出配准质量（内点率/RMSE/可观性）
     *@return 配准成功时为 true
     * **/
    bool regisLocal(const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& source_cloud,
                    const Eigen::Matrix4d& initial_pose,
                    Eigen::Matrix4d& measurement,
                    Eigen::MatrixXd& sqrt_information,
                    RegistrationQuality& quality)
    {
      measurement = Eigen::Matrix4d::Identity();
      sqrt_information.resize(0, 6);
      quality = RegistrationQuality();
      if (!initialized_ || !source_cloud || source_cloud->empty() || !initial_pose.allFinite() ||
          prior_map_frames_.empty())
      {
        return false;
      }

      const Eigen::Vector3d position = initial_pose.block<3, 1>(0, 3);
      int nearest_index = -1;
      double best_distance = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < prior_map_frames_.size(); ++i)
      {
        const PriorMapFrame& frame = prior_map_frames_[i];
        if (frame.local_map.empty())
        {
          continue;
        }
        const double distance = (frame.pose.translation() - position).squaredNorm();
        if (distance < best_distance)
        {
          best_distance = distance;
          nearest_index = static_cast<int>(i);
        }
      }
      if (nearest_index < 0)
      {
        return false;
      }
      const PriorMapFrame& prior = prior_map_frames_[nearest_index];

      const int num_neighbors = config_server_.get<int>("gicp/num_neighbors", 15);
      const double min_inlier_ratio = config_server_.get<double>("gicp/min_inlier_ratio", 0.5);
      const double min_eigenvalue = config_server_.get<double>("gicp/min_eigenvalue", 1.0e-6);
      const double max_condition = config_server_.get<double>("gicp/max_condition", 1.0e8);
      const double scan2map_weight = config_server_.get<double>("gicp/scan2map_weight", 20.0);
      const double max_rmse = config_server_.get<double>("gicp/max_rmse", 0.2);

      try
      {
        const auto source_preprocessed = small_gicp::preprocess_points(
          toPointVector(*source_cloud), setting_.downsampling_resolution, num_neighbors, setting_.num_threads);
        const auto target_preprocessed = small_gicp::preprocess_points(
          toPointVector(prior.local_map), setting_.downsampling_resolution, num_neighbors, setting_.num_threads);
        if (!source_preprocessed.first || !target_preprocessed.first ||
            source_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors) ||
            target_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
        {
          return false;
        }

        Eigen::Isometry3d init = Eigen::Isometry3d::Identity();
        init.matrix() = prior.pose.inverse().matrix() * initial_pose;
        const small_gicp::RegistrationResult result = small_gicp::align(
          *target_preprocessed.first, *source_preprocessed.first, *target_preprocessed.second, init, setting_);
        if (!result.converged)
        {
          DX_LOG_ERROR("regisLocal", "regis local not converged !!!");
          return false;
        }

        const double inlier_ratio =
          static_cast<double>(result.num_inliers) / static_cast<double>(source_preprocessed.first->size());
        if (inlier_ratio < min_inlier_ratio)
        {
          DX_LOG_WARN("relocalization", "regis local rejected: inlier_ratio={:.4f} min_inlier_ratio={:.4f}", inlier_ratio, min_inlier_ratio);
          return false;
        }

        measurement = (prior.pose * result.T_target_source).matrix();
        if (!measurement.allFinite())
        {
          return false;
        }

        const double rmse = calculateGeometricRmse(result, *source_preprocessed.first, *target_preprocessed.second);

        if (!std::isfinite(rmse) || rmse > max_rmse)
        {
          DX_LOG_WARN("relocalization", "regis local rejected: rmse={:.4f} max_rmse={:.4f}", rmse, max_rmse);
          return false;
        }

        const Eigen::Matrix<double, 6, 6> information = 0.5 * (result.H + result.H.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
        if (solver.info() != Eigen::Success)
        {
          return false;
        }

        const double max_eigenvalue = solver.eigenvalues().maxCoeff();
        const double observed_min_eigenvalue = solver.eigenvalues().minCoeff();
        if (max_eigenvalue <= 0.0)
        {
          return false;
        }
        const double threshold = std::max(min_eigenvalue, max_eigenvalue / max_condition);
        std::vector<int> observable;
        observable.reserve(6);
        for (int i = 0; i < 6; ++i)
        {
          if (solver.eigenvalues()(i) > threshold)
          {
            observable.push_back(i);
          }
        }
        if (observable.empty())
        {
          return false;
        }

        sqrt_information.resize(static_cast<Eigen::Index>(observable.size()), 6);
        for (std::size_t row = 0; row < observable.size(); ++row)
        {
          const int i = observable[row];
          sqrt_information.row(static_cast<Eigen::Index>(row)) =
            scan2map_weight * std::sqrt(solver.eigenvalues()(i) / max_eigenvalue) * solver.eigenvectors().col(i).transpose();
        }

        quality.ok = true;
        quality.inlier_ratio = inlier_ratio;
        quality.rmse = rmse;
        quality.min_eigenvalue = observed_min_eigenvalue;
        quality.condition = observed_min_eigenvalue > 0.0
                              ? max_eigenvalue / observed_min_eigenvalue
                              : std::numeric_limits<double>::infinity();
        DX_LOG_INFO("registration",
                    "ok: {} ; inlier_ratio: {:.3f} ; rmse: {:.3f} ; min_eigenvalue: {:.3e} ; condition: {:.3e}",
                    quality.ok, quality.inlier_ratio, quality.rmse, quality.min_eigenvalue, quality.condition);
        DX_LOG_INFO("registration", "regis local success");
        return quality.ok;
      }
      catch (const std::exception& ex)
      {
        ROS_WARN("Local GICP failed: %s", ex.what());
        return false;
      }
    }

  private:
    struct AnchorQuality
    {
      double rmse = std::numeric_limits<double>::infinity();
      double min_eigenvalue = 0.0;
      double condition = std::numeric_limits<double>::infinity();
      double inlier_ratio = 0.0;
    };

    /**@brief 根据配准质量，判断是否需要将current锚点换成candidate锚点
     *@param candidate 候选锚点配准质量
     *@param current 当前锚点配准质量
     *@param has_current 当前是否有候选通过
     *@param min_inlier_ratio 最低内点率阈值
     *@param rmse_tolerance 最高均方根误差阈值
     *@param eigenvalue_tolerance 最低特征值阈值
     *@param condition_tolerance 最低条件数阈值
     *@return 需要交换最优候选时为true
     * **/
    static bool shouldReplaceAnchor(const AnchorQuality& candidate, const AnchorQuality& current, const bool has_current,
                               const double min_inlier_ratio, const double rmse_tolerance,
                               const double eigenvalue_tolerance, const double condition_tolerance)
    {
      if (candidate.inlier_ratio < min_inlier_ratio) //内点率小于阈值
      {
        return false;
      }
      if (!has_current)
      {
        return true;
      }

      if (std::abs(candidate.rmse - current.rmse) > rmse_tolerance) //对比rmse
      {
        return candidate.rmse < current.rmse;
      }

      const double eigenvalue_denom = std::max({std::abs(candidate.min_eigenvalue), std::abs(current.min_eigenvalue), 1.0e-12});
      if (std::abs(candidate.min_eigenvalue - current.min_eigenvalue) / eigenvalue_denom > eigenvalue_tolerance) //对比特征值
      {
        return candidate.min_eigenvalue > current.min_eigenvalue;
      }

      const double condition_denom = std::max({std::abs(candidate.condition), std::abs(current.condition), 1.0e-12});
      if (std::abs(candidate.condition - current.condition) / condition_denom > condition_tolerance) //对比条件数
      {
        return candidate.condition < current.condition;
      }

      return false;
    }

    [[nodiscard]]double calculateGeometricRmse(const small_gicp::RegistrationResult& result,
                                  const small_gicp::PointCloud& source,
                                  const small_gicp::KdTree<small_gicp::PointCloud>& target_tree) const
    {
      const double max_distance = setting_.max_correspondence_distance;
      if (!result.T_target_source.matrix().allFinite() || !std::isfinite(max_distance) || max_distance < 0.0)
      {
        return std::numeric_limits<double>::infinity();
      }

      const double max_squared_distance = max_distance * max_distance;
      if (!std::isfinite(max_squared_distance))
      {
        return std::numeric_limits<double>::infinity();
      }

      double sum_squared_distances = 0.0;
      std::size_t num_inliers = 0;
      for (std::size_t i = 0; i < source.size(); ++i)
      {
        const Eigen::Vector4d transformed_point = result.T_target_source * source.point(i);
        std::size_t target_index = 0;
        double squared_distance = 0.0;
        if (target_tree.nearest_neighbor_search(transformed_point, &target_index, &squared_distance) == 0 ||
            !std::isfinite(squared_distance) || squared_distance > max_squared_distance)
        {
          continue;
        }

        sum_squared_distances += squared_distance;
        ++num_inliers;
      }

      if (num_inliers == 0 || !std::isfinite(sum_squared_distances))
      {
        return std::numeric_limits<double>::infinity();
      }
      return std::sqrt(sum_squared_distances / static_cast<double>(num_inliers));
    }

    bool validateAnchorObservability(const small_gicp::RegistrationResult& result,
                                     Eigen::Matrix<double, 6, 6>& covariance,
                                     double& min_eigenvalue_out,
                                     double& condition_out) const
    {
      covariance.setZero();
      min_eigenvalue_out = 0.0;
      condition_out = std::numeric_limits<double>::infinity();
      if (!result.H.allFinite())
      {
        ROS_WARN("Information matrix contains non-finite values");
        return false;
      }

      const Eigen::Matrix<double, 6, 6> information = 0.5 * (result.H + result.H.transpose());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
      if (solver.info() != Eigen::Success)
      {
        ROS_WARN("Failed to decompose information matrix");
        return false;
      }

      const double min_eigenvalue = solver.eigenvalues().minCoeff();
      const double max_eigenvalue = solver.eigenvalues().maxCoeff();
      const double min_threshold = config_server_.get<double>("gicp/min_eigenvalue", 1.0e-6);
      const double max_condition = config_server_.get<double>("gicp/max_condition", 1.0e8);
      const double condition = min_eigenvalue > 0.0
                                 ? max_eigenvalue / min_eigenvalue
                                 : std::numeric_limits<double>::infinity();

      if (!std::isfinite(min_eigenvalue) || !std::isfinite(max_eigenvalue) || min_eigenvalue <= min_threshold)
      {
        ROS_WARN("Information matrix is rank deficient (min eigenvalue %.3e)", min_eigenvalue);
        return false;
      }
      if (max_eigenvalue <= 0.0 || max_eigenvalue / min_eigenvalue > max_condition)
      {
        ROS_WARN("Information matrix is ill-conditioned (condition %.3e)", max_eigenvalue / min_eigenvalue);
        return false;
      }

      min_eigenvalue_out = min_eigenvalue;
      condition_out = max_eigenvalue / min_eigenvalue;

      Eigen::Matrix<double, 6, 6> candidate = information.inverse();
      if (!candidate.allFinite())
      {
        ROS_WARN("Covariance contains non-finite values");
        return false;
      }

      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> covariance_solver(candidate);
      if (covariance_solver.info() != Eigen::Success || covariance_solver.eigenvalues().minCoeff() <= 0.0)
      {
        ROS_WARN("Covariance is not positive definite");
        return false;
      }

      covariance = 0.5 * (candidate + candidate.transpose());
      return true;
    }

    static Eigen::Matrix<double, 6, 6> toTranslationFirstCovariance(const Eigen::Matrix<double, 6, 6>& covariance)
    {
      constexpr int order[6] = {3, 4, 5, 0, 1, 2};
      Eigen::Matrix<double, 6, 6> converted;
      for (int i = 0; i < 6; ++i)
      {
        for (int j = 0; j < 6; ++j)
        {
          converted(i, j) = covariance(order[i], order[j]);
        }
      }
      return converted;
    }

    static Eigen::Matrix<double, 6, 6> rotateCovarianceToBodyFrame(
      const Eigen::Matrix<double, 6, 6>& covariance_level, const Eigen::Matrix3d& R_level_body)
    {
      const Eigen::Matrix3d R_body_level = R_level_body.transpose();
      Eigen::Matrix<double, 6, 6> transform = Eigen::Matrix<double, 6, 6>::Zero();
      transform.block<3, 3>(0, 0) = R_body_level;
      transform.block<3, 3>(3, 3) = R_body_level;
      const Eigen::Matrix<double, 6, 6> rotated = transform * covariance_level * transform.transpose();
      return 0.5 * (rotated + rotated.transpose());
    }

    static bool poseToIsometry(const geometry_msgs::Pose& pose, Eigen::Isometry3d& isometry)
    {
      Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
      if (!rotation.coeffs().allFinite() || rotation.norm() <= 1.0e-12)
      {
        return false;
      }
      rotation.normalize();

      isometry = Eigen::Isometry3d::Identity();
      isometry.linear() = rotation.toRotationMatrix();
      isometry.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
      return isometry.matrix().allFinite();
    }

    static Eigen::Affine3f toAffine(const geometry_msgs::TransformStamped& transform)
    {
      const auto& translation = transform.transform.translation;
      const auto& rotation = transform.transform.rotation;
      Eigen::Quaternionf quaternion(rotation.w, rotation.x, rotation.y, rotation.z);
      quaternion.normalize();

      Eigen::Affine3f affine = Eigen::Affine3f::Identity();
      affine.linear() = quaternion.toRotationMatrix();
      affine.translation() = Eigen::Vector3f(translation.x, translation.y, translation.z);
      return affine;
    }

    [[nodiscard]]pcl::PointCloud<pcl::PointXYZI>::Ptr cropVehicleBody(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input,
                                                         const ros::Time& stamp,
                                                         const tf2_ros::Buffer& tf_buffer) const
    {
      if (!input || input->empty())
      {
        ROS_WARN("CropBox input cloud is empty");
        return nullptr;
      }
      if (!config_server_.get<bool>("cropbox/enable", true))
      {
        return input;
      }

      const double min_x = config_server_.get<double>("cropbox/min_x", -0.6);
      const double max_x = config_server_.get<double>("cropbox/max_x", 0.6);
      const double min_y = config_server_.get<double>("cropbox/min_y", -0.6);
      const double max_y = config_server_.get<double>("cropbox/max_y", 0.6);
      const double min_z = config_server_.get<double>("cropbox/min_z", -0.3);
      const double max_z = config_server_.get<double>("cropbox/max_z", 1.8);
      if (min_x >= max_x || min_y >= max_y || min_z >= max_z)
      {
        ROS_WARN("Invalid cropbox bounds");
        return nullptr;
      }

      std::string crop_frame = config_server_.get<std::string>("cropbox/frame", "");
      if (crop_frame.empty())
      {
        crop_frame = config_server_.get<std::string>("ros/base_frame", "base_link");
      }
      const std::string cloud_frame = config_server_.get<std::string>("ros/cloud_frame", "body");
      const double tf_timeout = config_server_.get<double>("gicp/tf_timeout", 0.1);

      Eigen::Affine3f crop_transform = Eigen::Affine3f::Identity();
      if (crop_frame != cloud_frame)
      {
        geometry_msgs::TransformStamped transform;
        try
        {
          transform = tf_buffer.lookupTransform(crop_frame, cloud_frame, stamp, ros::Duration(tf_timeout));
        }
        catch (const tf2::TransformException& ex)
        {
          ROS_WARN("Failed to lookup transform %s -> %s: %s", crop_frame.c_str(), cloud_frame.c_str(), ex.what());
          return nullptr;
        }
        crop_transform = toAffine(transform);
      }

      pcl::PointCloud<pcl::PointXYZI>::Ptr output(new pcl::PointCloud<pcl::PointXYZI>());
      pcl::CropBox<pcl::PointXYZI> crop;
      crop.setInputCloud(input);
      crop.setMin(Eigen::Vector4f(static_cast<float>(min_x), static_cast<float>(min_y), static_cast<float>(min_z), 1.0f));
      crop.setMax(Eigen::Vector4f(static_cast<float>(max_x), static_cast<float>(max_y), static_cast<float>(max_z), 1.0f));
      crop.setTransform(crop_transform);
      crop.setNegative(config_server_.get<bool>("cropbox/negative", true));
      crop.filter(*output);
      return output;
    }

    static std::vector<Eigen::Vector3f> toPointVector(const pcl::PointCloud<pcl::PointXYZI>& cloud)
    {
      std::vector<Eigen::Vector3f> points;
      points.reserve(cloud.size());
      for (const auto& point : cloud.points)
      {
        if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
        {
          points.emplace_back(point.x, point.y, point.z);
        }
      }
      return points;
    }

    std::vector<PriorMapFrame>& prior_map_frames_;
    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    ros::Publisher regis_source_pub_;
    ros::Publisher regis_target_pub_;
    small_gicp::RegistrationSetting setting_;
    bool initialized_ = false;
  };
}

#endif //DX_LOCALIZATION_REGIS_FACTOR_HPP
